"""Basic Scan Matching demo"""
from robot import Robot, setup_ctrl
from modules.scan_matcher import SE2ScanMatcher
from modules.occupancy import OccupancyGrid2D
from modules.visualization import RerunLiveVisualizer
from atexit import register
import time

bot = Robot()
ctrl = setup_ctrl(bot)
matcher = SE2ScanMatcher()
occ = OccupancyGrid2D()
viz = RerunLiveVisualizer(spawn=False, save_path="./data/tests/first_test.rrd")
bot.start()

def stop():
    bot.running = False
    ctrl.alive = False

ctrl.setTrigger("Start", stop)
register(stop)

prev_scan = bot.lidar.process_scan(bot.lidar.get())
start_time = time.time()

while bot.running:
    curr_time = time.time()
    dt = curr_time - start_time
    start_time = curr_time

    # Handle driving
    v, steer = ctrl.get_drive_inputs(bot.max_speed, 22)
    scan, measurements = bot.drive(v, steer, curr_time)
    v = measurements['rpm']  # fetch the latest instead of the expected.

    # Transforms and Scan Matching
    odom_delta = matcher.add_ackerman(v, steer, dt, kRPM=bot.kRPM, kSteer=bot.kSteer)
    sm_delta, cov = matcher.add_scan(scan, 0.0, 0.02)

    bot.pose *= odom_delta*sm_delta  # not really necessary, matcher already handles that.
    pose = matcher.get_pose()
    occ.update_scan(scan, pose)
    viz.log_state(
        pose,
        scan,
        matcher.get_map(),
        None,
        None, # occ.trinary_image(),  # TODO: This will fill up space REALLY quickly.
        cov,
        ("runtime", {"timestamp": curr_time}),
        measurements
    )

