"""
Robot layer for TriARC: ties the VESC, RPLidar and gamepad together.

Units used by drive():
    v      target motor speed in eRPM
    steer  steering command in [-MAX_STEER_DEG, MAX_STEER_DEG]
    scan   (N, 2) points in the sensor frame, metres
"""
import os
import signal
import sys
import time
from atexit import register

import numpy as np
from spatialmath import SE2

from hardware.rplidar import RPLidar
from hardware.VESC import VESCInterface
from hardware.xbctrl import XboxController

MAX_STEER_DEG = 22
KRPM = np.pi * 0.05 / (60 * 11.838)  # eRPM -> m/s
KSTEER = 1.0                         # steering command -> wheel angle [deg]
LOW_BATTERY_V = 11.0
LOW_BATTERY_PERIOD_S = 5.0


# ── live robot ────────────────────────────────────────────────────────────────

class Robot:
    def __init__(self, max_speed=10000, steer_bias=0.05, scan_timeout=2.0,
                 quality_threshold=50):
        self.max_speed = max_speed
        self.scan_timeout = scan_timeout
        self.quality_threshold = quality_threshold
        self.kRPM = KRPM
        self.kSteer = KSTEER
        self.pose = SE2()

        self._running = False
        self._closed = False
        self._last_battery_warning = -np.inf

        self.vesc = VESCInterface(steer_bias=steer_bias)
        self.lidar = RPLidar()
        # RPLidar() takes over SIGINT/SIGTERM to shut down only itself, which
        # leaves the main loop blocked on a dead lidar. Take them back so that
        # both unwind the program and run the atexit cleanup.
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGTERM, lambda signum, _: sys.exit(128 + signum))
        register(self.close)

        if not self.lidar.connect():
            raise ConnectionError("Failed to connect to RPLidar")

    # ── lifecycle ─────────────────────────────────────────────────────────

    def start(self):
        self.lidar.start_scanning()
        self._running = True

    @property
    def running(self):
        return self._running

    @running.setter
    def running(self, val):
        # Only a flag: this is set from gamepad threads, and touching the serial
        # ports there would race with drive(). Hardware is released in close().
        self._running = bool(val)

    def close(self):
        """Stop the motor and release hardware. Safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        self._running = False
        print("[ROBOT] Shutting down...")
        for step in (self.vesc.close, self.lidar.exit):  # motor first
            try:
                step()
            except Exception as e:
                print(f"[ROBOT] Cleanup step {step.__qualname__} failed: {e}")

    # ── control ───────────────────────────────────────────────────────────

    @property
    def steer_bias(self):
        return self.vesc.sb

    @steer_bias.setter
    def steer_bias(self, b):
        self.vesc.sb = b

    def drive(self, v, steer, timestamp=None):
        """
        Send a drive command, then block until the next lidar scan.

        Returns:
            scan: (N, 2) points in the sensor frame
            telemetry: dict of VESC values (always has "rpm"), plus the applied
                "steer" and "timestamp"
        """
        if not self._running:
            v = 0
        v = int(np.clip(v, -self.max_speed, self.max_speed))
        steer = float(np.clip(steer, -MAX_STEER_DEG, MAX_STEER_DEG))
        self.vesc.set_rpm(v)
        self.vesc.set_servo(steer)

        scan = self._wait_for_scan()
        if not self._running:  # stop requested while we were waiting
            self.vesc.set_rpm(0)

        telemetry = self._read_telemetry()
        telemetry["steer"] = steer
        telemetry["timestamp"] = time.time() if timestamp is None else timestamp
        return scan, telemetry

    def _wait_for_scan(self):
        """Next non-empty scan. Stops the motor and raises if the lidar stalls."""
        deadline = time.monotonic() + self.scan_timeout
        while time.monotonic() < deadline:
            if self.lidar.updated:
                scan = self.lidar.process_scan(self.lidar.get(), self.quality_threshold)
                if len(scan):
                    return scan
            time.sleep(0.001)
        self.vesc.set_rpm(0)
        raise TimeoutError(f"No usable lidar scan in {self.scan_timeout} s")

    def _read_telemetry(self):
        values = self.vesc.get_latest_values()
        if not values:  # nothing received from the VESC yet
            return {"rpm": 0.0}

        now = time.monotonic()
        v_in = values.get("v_in")
        if (v_in is not None and v_in < LOW_BATTERY_V
                and now - self._last_battery_warning >= LOW_BATTERY_PERIOD_S):
            print("[ROBOT] Low battery:", v_in)
            self._last_battery_warning = now
        return dict(values)


# ── gamepad ───────────────────────────────────────────────────────────────────

class DriveController(XboxController):
    """Gamepad drive mapping: RT forward, LT reverse, left stick steers."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.alive = True

    def get_drive_inputs(self, max_speed, max_steer):
        """Returns (v [eRPM], steer). Zero if stopped or the pad is unplugged."""
        if not self.alive or not os.path.exists(self.device_file):
            # Drop latched values so a reconnect doesn't resume the old command.
            self.RT = self.LT = self.LJoyX = 0
            return 0, 0.0
        throttle = np.clip(self.RT - self.LT, -1.0, 1.0)
        turn = np.clip(self.LJoyX, -1.0, 1.0)
        return int(throttle * max_speed), float(turn * max_steer)


def setup_ctrl(bot, speed_step=2500, bias_step=0.05):
    """
    Create the gamepad and bind the tuning controls to the D-pad.
    Start is left unbound so the calling script decides what stopping means.
    """
    ctrl = DriveController()

    def change_speed(add):
        bot.max_speed = max(0, bot.max_speed + add)
        print("Max Speed:", bot.max_speed, "eRPM")

    def change_bias(add):
        bot.steer_bias = max(min(bot.steer_bias + add, 0.5), -0.5)
        print("VESC Bias:", round(bot.steer_bias, 3))

    ctrl.setTrigger("UD", change_speed, add=speed_step)
    ctrl.setTrigger("DD", change_speed, add=-speed_step)
    ctrl.setTrigger("LD", change_bias, add=-bias_step)
    ctrl.setTrigger("RD", change_bias, add=bias_step)

    return ctrl