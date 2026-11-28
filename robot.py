from hardware.rplidar import RPLidar
from hardware.VESC import VESCInterface
import time
import numpy as np
from atexit import register

class ReplayRobot:
    def __init__(self, frames: list[ReplayFrame], vesc_filter=None):
        if not frames:
            raise ValueError("ReplayRobot requires at least one frame")

        self.vesc_bias = 0.05
        self.vesc_filter = vesc_filter
        self._running = False

        self.frames = frames
        self.frame_idx = 1  # frame 0 is consumed by initial prev_scan pull

        self.vesc = ReplayVESC(frames)
        self.lidar = ReplayLidar(frames)

        self.pose = SE2()
        self.max_speed = 10000
        self.kRPM = (np.pi * 0.05 / (60 * 11.838))
        self.kSteer = 22 / 22

    @property
    def running(self):
        return self._running and self.frame_idx < len(self.frames)

    @running.setter
    def running(self, val):
        if self._running and not val:
            self.close()
        self._running = val

    def start(self):
        self._running = True
        self.lidar.start_scanning()

    def close(self):
        self.lidar.disconnect()
        self.lidar.cleanup()
        self.vesc.close()

    def drive(self, v, steer, timestamp=None):
        # Preserve the call pattern from real Robot.drive()
        self.vesc.set_rpm(int(v))
        self.vesc.set_servo(steer)

        idx = min(self.frame_idx, len(self.frames) - 1)
        frame = self.frames[idx]
        self.vesc.frame_index = idx

        telemetry = dict(frame.telemetry)
        telemetry["steer"] = float(telemetry.get("steer", steer))
        telemetry.setdefault("timestamp", frame.timestamp_s if timestamp is None else timestamp)

        scan = np.asarray(frame.scan_local, dtype=np.float64)

        self.frame_idx += 1
        self.lidar._idx_for_get = self.frame_idx
        if self.frame_idx >= len(self.frames):
            self._running = False

        return scan, telemetry

class Robot:
    def __init__(self, max_speed=10000, steer_bias=0.05):
        self.vesc = VESCInterface(steer_bias=steer_bias)

        self.lidar = RPLidar()
        self.lidar.connect()
        self.lidar.start_scanning()
        self.cleanup_funcs = [self.vesc.close, self.lidar.exit]
        self.odom = np.array([0, 0, 0], dtype=np.float32)
        self._running = True
        register(self.exit)


        self.pose = SE2()
        self.max_speed = 10000
        self.kRPM = (np.pi * 0.05 / (60 * 11.838))
        self.kSteer = 22 / 22

        self.rpm = 0.0
        self.last_rpm = 0.0
        self.vbat = 11.1
        self.steer = 0.0

        self.max_speed = max_speed

        self.start = time.time()
        self.dt = 0.0
        self.measurements = self.vesc.get_latest_values()
        self.odom = np.array([0, 0, 0], dtype=np.float32)

    @property
    def running(self):
        return self._running and self.frame_idx < len(self.frames)

    @running.setter
    def running(self, val):
        if self._running and not val:
            self.close()
        self._running = val

    @property
    def steer_bias(self):
        return self.vesc.sb

    @steer_bias.setter
    def steer_bias(self, b):
        self.vesc.sb = b

    def calc_odom(self):
        """
        Same odometry model as giving_up.py.
        Odometry is in meters.
        """
        self.dt = time.time() - self.start
        self.start = time.time()
        v = self.rpm * (np.pi * 0.038 / (60 * 11.838))  # wheel radius 0.038, reduction 11.838
        dx = v * np.cos(self.odom[2])
        dy = v * np.sin(self.odom[2])
        dtheta = v / 0.324 * np.tan(self.steer)  # wheelbase = 0.324m
        return np.array([dx, dy, dtheta]) * self.dt

    def update(self, v, steer):
        v = int(np.clip(v, -1, 1)*self.max_speed)
        steer = np.clip(steer, -22, 22)
        self.vesc.set_rpm(v)
        self.vesc.set_servo(steer)
        self.steer = np.deg2rad(steer)

        scan = self.lidar.get()
        m = self.vesc.get_latest_values()
        if m is not None:
            self.rpm = m.rpm
            self.vbat = m.v_in
            self.measurements = m
            if self.vbat < 11.0:
                print("Low battery:", self.vbat)
        else:
            self.rpm = self.last_rpm
        self.last_rpm = self.rpm

        dx = self.calc_odom()
        self.odom += dx

        return dx, scan

    def set_odom(self, odom):
        self.odom = np.array(odom)

    def exit(self):
        if self.alive:
            print("[ROBOT] Shutting down...")
            for func in self.cleanup_funcs:
                func()
            self.alive = False

def init_bot(ctrl, **kwargs):
    robot = Robot(**kwargs)

    def change_speed(add):
        robot.max_speed += add
        print("Max Speed:", robot.max_speed, "eRPM")

    def change_bias(add):
        robot.steer_bias = max(min(robot.steer_bias + add, 0.5), -0.5)
        print("VESC Bias:", robot.steer_bias)

    ctrl.setTrigger("Start", robot.exit)
    ctrl.setTrigger("UD", change_speed, add=2500)
    ctrl.setTrigger("DD", change_speed, add=-2500)
    ctrl.setTrigger("LD", change_bias, add=-0.05)
    ctrl.setTrigger("RD", change_bias, add=0.05)

    return robot