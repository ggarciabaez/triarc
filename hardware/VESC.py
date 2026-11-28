import time
from pyvesc import VESC
try:
    from hardware.utils import find_port_by_vid_pid
except ModuleNotFoundError:
    from .utils import find_port_by_vid_pid
import math
from operator import itemgetter

def clip(x, lo, hi):
    return max(lo, min(x, hi))

class VESCInterface:
    """
    Interface class to control a VESC via UART using PyVESC.
    Provides command methods and telemetry reading (via GetValues).
    """
    VID = 0x0483
    PID = 0x5740
    def __init__(self, port: str = None, baudrate: int = 115200, heartbeat=False, steer_bias=0):
        """
        Initialize the serial port, start a read thread for telemetry.
        :param port: Serial port (e.g. '/dev/ttyUSB0' or 'COM3')
        :param baudrate: Baud rate for UART
        :param timeout: Serial read timeout
        """
        self.prev_vals = None
        if port is None:
            port = find_port_by_vid_pid(self.VID, self.PID)
            if port is None:
                raise ValueError("No serial port found for VESC. Specify port manually.")
        self.esc = VESC(port, False, heartbeat)
        # latest telemetry
        self.latest_values = None
        print(f"VESCInterface opened on {port} @ {baudrate} baud")
        self.servo_pos = 0
        self.set_servo(self.servo_pos+steer_bias)
        self.prev_measure_time = time.perf_counter()
        self.heartbeat = heartbeat
        self.sb = steer_bias

    # --- Control methods ---
    def set_duty_cycle(self, duty: float):
        """
        :param duty: duty cycle in range [-1e5, +1e5] (see VESC docs)
        """
        try:
            self.esc.set_duty_cycle(duty)
        except Exception as e:
            if "is not open" in str(e):
                pass

    def set_current(self, current: int):
        """Set motor current in A (positive or negative)."""
        try:
            self.esc.set_current(current*1000)
        except Exception as e:
            if "is not open" in str(e):
                pass

    def set_rpm(self, rpm: int):
        """Set target RPM."""
        try:
            self.esc.set_rpm(rpm)
        except Exception as e:
            if "is not open" in str(e):
                pass

    def set_servo(self, servo: float):
        """Set servo position in range [-22, 22]"""
        try:
            self.esc.set_servo(clip(servo / 22 + 0.5 + self.sb, 0, 1))
            self.servo_pos = servo
        except Exception as e:
            if "is not open" in str(e):
                pass

    # --- Telemetry / state methods ---
    def get_latest_values(self, msg_filter=None):
        """Return the latest GetValues message (or None if none yet)."""
        try:
            vals = self.esc.get_measurements()
            if vals is not None:
                vals = vals.__dict__
                self.prev_vals = vals
            else:
                vals = self.prev_vals
            if msg_filter is not None:
                vals = itemgetter(*msg_filter)(vals)
                vals = {msg_filter[i]: vals[i] for i in range(len(msg_filter))}
            if vals is None:
                return self.prev_vals
            return vals
        except Exception as e:
            if "is not open" in str(e):
                print("Exception hit.")
                print(str(e))
                return self.prev_vals

    # --- Clean up ---
    def close(self):
        """Stop the read thread and close the serial."""
        self.esc.set_rpm(0)
        self.esc.set_current(0)
        self.esc.set_duty_cycle(0)
        self.esc.set_servo(0.5)
        if self.heartbeat:
            self.esc.stop_heartbeat()
        self.esc.serial_port.flush()
        self.esc.serial_port.close()

    # TODO: check this and make sure it's actually good.
    def get_odom(self, theta=0, L=0.324, wheel_radius=0.0762):
        measurements = self.esc.get_measurements()
        if measurements is None and self.esc.serial_port.isOpen():
            for i in range(100):
                measurements = self.esc.get_measurements()
                if measurements is not None:
                    break
                time.sleep(0.01)
            else:
                raise RuntimeError("Failed to get measurements from VESC")
        measure_time = time.perf_counter()
        dt = measure_time - self.prev_measure_time
        self.prev_measure_time = measure_time
        rpm = measurements.rpm * 1
        v = (measurements.rpm / 60.0) * (2.0 * 3.141592653589793 * wheel_radius) * dt
        return [v*math.cos(theta), v*math.sin(theta), v/L*math.tan(math.radians(self.servo_pos))]

if __name__ == "__main__":
    vesc = VESCInterface()
    while True:
        print(vesc.get_odom())
        time.sleep(0.1)