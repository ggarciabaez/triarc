"""Pure pursuit on a metric Raceline."""
import numpy as np

from modules.track import Raceline
from modules.utilities import CarParams

from .base import Command, VehicleState
from .tracking import RacelineController

def wrap_angle(a):
    return np.arctan2(np.sin(a), np.cos(a))


class PurePursuit(RacelineController):
    """
    Steers along the arc that reaches a point one lookahead distance down the
    raceline; takes speed from the raceline's velocity profile.

    `target` holds the latest lookahead point [x, y]. See RacelineController for
    the tracking attributes.
    """

    def __init__(
        self,
        raceline: Raceline,
        car: CarParams = None,
        lookahead_min: float = 0.6,    # m
        lookahead_gain: float = 0.35,  # s, extra lookahead per m/s
        lookahead_max: float = 2.0,    # m
        speed_scale: float = 1.0,      # fraction of the velocity profile
        speed_preview: float = 0.25,   # s, read the profile this far ahead
        max_lateral: float = None,     # m, stop beyond this; default: track width
    ):
        self.lookahead_min = lookahead_min
        self.lookahead_gain = lookahead_gain
        self.lookahead_max = lookahead_max
        self.speed_preview = speed_preview
        super().__init__(raceline, car, speed_scale, max_lateral)

    def reset(self):
        super().reset()
        self.target = None

    def __call__(self, state: VehicleState, elapsed: float = None) -> Command:
        self._update_tracking(state)
        speed = max(state.speed, 0.0)

        lookahead = np.clip(self.lookahead_min + self.lookahead_gain * speed,
                            self.lookahead_min, self.lookahead_max)
        self.target = self.line.interpolate(self.s + lookahead)

        dx, dy = self.target - (state.x, state.y)
        alpha = np.arctan2(dy, dx) - state.yaw
        # Use the real distance to the target, which differs when off the line.
        dist = max(np.hypot(dx, dy), 1e-3)
        steer = np.arctan2(2.0 * self.car.wheelbase * np.sin(alpha), dist)
        steer = float(np.clip(steer, -self.car.max_steer, self.car.max_steer))

        v_ref = self.line.vprof.at(self.s + speed * self.speed_preview)
        v_cmd = 0.0 if self.off_track else float(
            np.clip(v_ref * self.speed_scale, 0.0, self.car.v_max))
        return Command(speed=v_cmd, steer=steer)
