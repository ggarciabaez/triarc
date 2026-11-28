import logging
from pyrplidar import PyRPlidar
import threading
from enum import Enum
import numpy as np
import signal
import time

try:
    from hardware.utils import find_port_by_vid_pid
except ModuleNotFoundError:
    from .utils import find_port_by_vid_pid

class ScanMode(Enum):
    STANDARD = "standard"
    EXPRESS_0 = "express_0"
    EXPRESS_1 = "express_1"
    BOOST = "boost"
    SENSITIVITY = "sensitivity"
    STABILITY = "stability"

# TODO: there's a weird bug where after a bit the lidar just starts ending scans really early.
class RPLidar:
    """
    Asynchronous RPLidar class that continuously fetches data in the background
    and makes the latest scan available through an array.
    """
    VID = 0x10c4
    PID = 0xea60
    def __init__(self, port="/dev/ttyUSB0", baudrate=256000, timeout=3,
                 motor_pwm=880, loglvl = logging.INFO):
        """
        Initialize the AsyncRPLidar class.

        Args:
            port (str): Serial port of the RPLidar
            baudrate (int): Baud rate for serial communication
            timeout (int): Serial timeout in seconds
            motor_pwm (int): Motor PWM value (0-1023)
        """
        temp = find_port_by_vid_pid(self.VID, self.PID)
        self.port = temp or port
        self.baudrate = baudrate
        self.timeout = timeout
        self.motor_pwm = motor_pwm

        # Data storage
        self.current_scan = []  # Points for current incomplete scan
        self.latest_complete_scan = []  # Most recent complete scan
        self.updated = False

        # Status flags
        self.is_connected = False
        self.is_scanning = False
        self.scan_thread = None
        self.stop_event = threading.Event()

        # Initialize logger
        self.logger = logging.getLogger("AsyncRPLidar")
        self.logger.setLevel(loglvl)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('[%(name)s | %(levelname)s] - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

        # Create lidar instance
        self.lidar = PyRPlidar()
        # Register cleanup function
        # atexit.register(self.cleanup)
        # Register signal handlers
        signal.signal(signal.SIGINT, self.cleanup)
        signal.signal(signal.SIGTERM, self.cleanup)

        # RPLidarA1 Properties
        self.scan_size = 360
        self.scan_rate_hz = 5.5
        self.detection_angle_degrees = 360
        self.distance_no_detection_mm = 12000
        self.detection_margin = 0
        self.offset_mm = 0

    def connect(self):
        """Connect to the RPLidar device."""
        if not self.is_connected:
            try:
                self.lidar.connect(port=self.port, baudrate=self.baudrate, timeout=self.timeout)
                self.is_connected = True
                self.logger.info(f"Connected to RPLidar on port {self.port}")

                # Get device info
                info = self.lidar.get_info()
                self.logger.info(f"Device info: {info}")

                # Get health
                health = self.lidar.get_health()
                self.logger.info(f"Device health: {health}")

                # Get sample rate
                sample_rate = self.lidar.get_samplerate()
                self.logger.info(f"Sample rate: {sample_rate}")

                # Set motor PWM
                self.lidar.set_motor_pwm(self.motor_pwm)
                return True
            except Exception as e:
                self.logger.error(f"Failed to connect to RPLidar: {e}")
                return False
        else:
            self.logger.warning("Already connected to RPLidar")
            return True

    def disconnect(self):
        """Disconnect from the RPLidar device."""
        self.stop_scanning()

        if self.is_connected:
            try:
                self.lidar.set_motor_pwm(0)
                self.lidar.stop()
                self.lidar.disconnect()
                self.is_connected = False
                self.logger.info("Disconnected from RPLidar")
                return True
            except Exception as e:
                self.logger.error(f"Failed to disconnect from RPLidar: {e}")
                return False
        return True

    def start_scanning(self, mode=ScanMode.BOOST):
        """
        Start scanning in the specified mode.

        Args:
            mode (ScanMode): The scanning mode to use
        """
        if not self.is_connected:
            if not self.connect():
                raise ConnectionError("Failed to connect to RPLidar")

        if self.is_scanning:
            self.logger.warning("Already scanning")
            return True

        # Reset status
        self.stop_event.clear()
        self.current_scan = []

        # Start scanning thread
        self.scan_thread = threading.Thread(target=self._scan_thread, args=(mode,), daemon=True)
        self.scan_thread.start()
        self.is_scanning = True
        self.logger.info(f"Started scanning in {mode if isinstance(mode, int) else mode.value} mode")
        return True

    def stop_scanning(self):
        """Stop scanning."""
        if self.is_scanning:
            self.stop_event.set()
            self.is_scanning = False
            if self.scan_thread and self.scan_thread.is_alive():
                self.scan_thread.join(timeout=3)
            self.logger.info("Stopped scanning")
            return True
        return False

    def _scan_thread(self, mode):
        """
        Background thread for continuous scanning.

        Args:
            mode (ScanMode): The scanning mode to use
        """
        try:
            # Select scan mode
            if isinstance(mode, int):
                scan_generator = self.lidar.start_scan_express(mode)
            elif mode == ScanMode.STANDARD:
                scan_generator = self.lidar.start_scan()
            # The next modes act weirdly when the program is just collecting the readings...
            elif mode == ScanMode.EXPRESS_0:
                scan_generator = self.lidar.start_scan_express(0)  # 7-8Hz, ~330pts
            elif mode == ScanMode.EXPRESS_1:
                scan_generator = self.lidar.start_scan_express(1)
            elif mode == ScanMode.BOOST:
                scan_generator = self.lidar.start_scan_express(2)  # Boost mode, 7.65Hz, ~1023pts w/o filter, 716 w/ filter
            elif mode == ScanMode.SENSITIVITY:
                scan_generator = self.lidar.start_scan_express(3)  # Sensitivity mode, 7.65Hz & 1041pts w/o filter, 814 w/ filter
            elif mode == ScanMode.STABILITY:
                scan_generator = self.lidar.start_scan_express(4)  # Stability mode, 7.6Hz & 641 w/o filter, 460 w/ filter
            else:
                self.logger.error(f"Unknown scan mode: {mode}")
                self.is_scanning = False
                return

            # Start scanning loop
            points_in_current_scan = 0
            current_scan_points = []
            for reading in scan_generator():
                if self.stop_event.is_set() or not self.is_scanning:
                    break

                # Convert reading to dict
                data = vars(reading)
                # If this is the start of a new scan
                if data['start_flag']:
                    if points_in_current_scan > 20:
                        # Start shift correction
                        # Store the completed scan
                        self.latest_complete_scan = np.array(current_scan_points)
                        start = np.argmin(self.latest_complete_scan[:, 1])
                        self.latest_complete_scan = np.roll(self.latest_complete_scan, -start, axis=0)

                        # Reset for new scan
                        current_scan_points.clear()
                        points_in_current_scan = 0
                        self.updated = True

                # Process the point
                # We can filter by quality here.
                if data["quality"] < 10 or data["distance"] < 10 or data["distance"] > 20000:
                    continue
                point = (data['distance']/1000.0, data['angle']*np.pi/180.0, data['quality'])
                current_scan_points.append(point)
                points_in_current_scan += 1

            self.logger.info("Scan thread terminated normally")

        except Exception as e:
            self.logger.error(f"Error in scan thread: {e}")

        finally:
            self.is_scanning = False
            self.lidar.stop()

    def get(self, block=True) -> np.ndarray:
        """
        Get the most recent complete scan.
        :param block: If True, block until a complete scan is available, otherwise return an empty list if no complete scan is available.
        Returns:
            points: Nx2 array of (distance, angle)
        """
        if block:
            while not self.updated:
                time.sleep(0.001)
            self.updated = False
        return np.array(self.latest_complete_scan.copy())

    def get_cartesian(self, block=True):
        scan = self.get(block)
        if scan.nbytes == 0:
            # TODO: this has to be a war crime somewhere
            self.logger.warning("No data available")
            return self.get_cartesian(block) if block else np.array([])
        d, a, q = scan.T
        return np.array([d*np.cos(a), d*np.sin(a), q]).T

    def set_motor_speed(self, pwm):
        """
        Set the motor speed (PWM value).

        Args:
            pwm (int): PWM value (0-1023)
        """
        if not 0 <= pwm <= 1023:
            self.logger.error(f"Invalid PWM value: {pwm}. Must be between 0 and 1023.")
            return False

        self.motor_pwm = pwm

        if self.is_connected:
            try:
                self.lidar.set_motor_pwm(pwm)
                self.logger.info(f"Motor PWM set to {pwm}")
                return True
            except Exception as e:
                self.logger.error(f"Failed to set motor PWM: {e}")
                return False
        return False

    @staticmethod
    def process_scan(scan_data, quality_threshold=50):
        """
        Converts a raw lidar scan into a filtered XY scan.
        :param scan_data: the raw lidar scan with distance, angle, quality.
        :return: a processed xy scan with quality
        """
        # Ensure scan_data is a numpy array
        if not isinstance(scan_data, np.ndarray):
            scan_data = np.array(scan_data)

        if scan_data.ndim != 2 or scan_data.shape[1] != 3:
            print(f"Error: Input data must be an Nx3 array, but got shape {scan_data.shape}")
            return np.array([]).reshape(0, 2)  # Return empty Mx2 array

        # 1. Create a boolean mask for high-quality points
        #    scan_data[:, 2] accesses the 'quality' column
        quality_mask = scan_data[:, 2] > quality_threshold

        # 2. Filter the original scan data using the mask
        high_quality_scans = scan_data[quality_mask]

        if high_quality_scans.shape[0] == 0:
            # No points met the quality threshold
            return np.array([]).reshape(0, 2)

        # 3. Extract filtered distances and angles
        distances = high_quality_scans[:, 0]
        angles = high_quality_scans[:, 1]  # Assumed to be in radians

        # 4. Convert polar (distance, angle) to Cartesian (x, y)
        #    x = d * cos(theta)
        #    y = d * sin(theta)
        x_points = distances * np.cos(angles)
        y_points = distances * np.sin(angles)

        # 5. Stack the x and y points into an Mx2 array
        #    np.vstack stacks them vertically, then .T transposes to Mx2
        xy_points = np.vstack((x_points, y_points)).T

        return xy_points

    # TODO: the different lidar scan modes make different bzslam laser params. implement it.
    def change_laser_obj_params(self, mode):
        pass

    # TODO: this really should be called exit
    def cleanup(self, *args, **kwargs):
        """Clean up resources when the object is destroyed."""
        self.logger.info("Cleaning up resources")
        self.stop_scanning()
        if self.disconnect():
            self.logger.info("Disconnected from RPLidar successfully")

    def exit(self, *args, **kwargs):
        self.cleanup(*args, **kwargs)

if __name__ == '__main__':
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots()
    lidar = RPLidar(baudrate=256000)
    lidar.start_scanning()
    plt.ioff()
    try:
        while True:
            points = lidar.get_cartesian()
            if len(points) > 0:
                ax.clear()
                ax.scatter(*(points.T[:2]), s=1)
                plt.pause(0.000000001)
    finally:
        lidar.exit()

