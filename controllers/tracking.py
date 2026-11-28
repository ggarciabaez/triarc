"""Bookkeeping shared by controllers that follow a Raceline."""
from abc import ABC

import numpy as np

from modules.track import Raceline
from modules.utilities import CarParams

from .base import Controller, VehicleState


def wrap_angle(a):
    return np.arctan2(np.sin(a), np.cos(a))


class RacelineController(Controller, ABC):
    """
    After each call these describe the car relative to the raceline:
        s              arc length of the closest point [m]
        lateral_error  signed offset, + is left [m]
        heading_error  car yaw minus line yaw [rad]
        ds             progress since the previous call [m]
        progress       total progress since reset() [m]
        laps           completed laps, counted from the starting position
        off_track      True if farther than `max_lateral` from the line
    """

    def __init__(
        self,
        raceline: Raceline,
        car: CarParams = None,
        speed_scale: float = 1.0,   # fraction of the velocity profile
        max_lateral: float = None,  # m, stop beyond this; default: track width
    ):
        self.line = raceline
        self.car = car or CarParams()
        self.speed_scale = speed_scale
        self.max_lateral = raceline.track_width if max_lateral is None else max_lateral
        if self.line.vprof is None:
            self.line.get_vprof(self.car)
        self.reset()

    def override_last(self, command):
        """Report the command actually sent, if it differs from the one returned."""

    def reset(self):
        self.s = None
        self.ds = 0.0
        self.progress = 0.0
        self.laps = 0
        self.lateral_error = 0.0
        self.heading_error = 0.0
        self.off_track = False

    def _update_tracking(self, state: VehicleState):
        s, d = self.line.world_to_frenet(state.x, state.y)
        if self.s is not None:
            half = 0.5 * self.line.length
            self.ds = (s - self.s + half) % self.line.length - half
            self.progress += self.ds
            # max() keeps jitter around the start line from recounting a lap.
            self.laps = max(self.laps, int(self.progress // self.line.length))
        self.s = s
        self.lateral_error = d
        self.heading_error = float(wrap_angle(state.yaw - self.line.yaw_at(s)))
        self.off_track = abs(d) > self.max_lateral
