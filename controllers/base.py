"""
Contract shared by all controllers.

Everything here is SI units in the Track frame: metres, m/s, radians, with
positive yaw and steering to the LEFT. Hardware units only appear in to_robot().
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class VehicleState:
    x: float            # m, track frame (rear axle)
    y: float            # m
    yaw: float          # rad
    speed: float = 0.0  # m/s, forward
    vy: float = None        # m/s, sideways (+ left), if measured
    yaw_rate: float = None  # rad/s, if measured


@dataclass
class Command:
    speed: float  # m/s
    steer: float  # rad, wheel angle


class Controller(ABC):
    @abstractmethod
    def __call__(self, state: VehicleState) -> Command:
        """Compute the command for the current state."""

    def reset(self):
        """Forget all history (new run, or the car was moved)."""


def to_robot(cmd: Command, bot, *, steer_sign: int):
    """
    Command -> (eRPM, steering command) for Robot.drive().

    steer_sign is +1 if a positive steering command turns the car left, -1 if it
    turns right. It has no default on purpose: check it with the wheels off the
    ground.
    """
    if steer_sign not in (-1, 1):
        raise ValueError("steer_sign must be +1 or -1")
    erpm = cmd.speed / bot.kRPM
    steer = steer_sign * np.rad2deg(cmd.steer) / bot.kSteer
    return float(erpm), float(steer)
