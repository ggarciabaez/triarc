"""
Residual RL on top of a base controller, following "Drive Fast, Learn Faster"
(arXiv 2505.07321).

    command = base controller command + policy residual

This is only the controller: it builds observations, applies the policy's
residual, enforces the safety filter and reports transitions. The replay buffer
and the learner live in the training code.

Observation (9 + 6*J values, fixed scales, clipped to [-1, 1]):
    vx, vy, yaw rate, lateral error, heading error,
    base steer, base speed, previous residual steer, previous residual speed,
    then J reference points, J left-edge points and J right-edge points ahead,
    each as (x, y) in the car frame.

Action, in [-1, 1]^2: [speed residual, steer residual]. Zero is exactly the
base controller.
"""
from dataclasses import dataclass

import numpy as np

from .base import Command, Controller, VehicleState
from .tracking import RacelineController, wrap_angle

N_CAR = 9


@dataclass
class Transition:
    obs: np.ndarray
    action: np.ndarray
    reward: float          # reward_scale * progress; 0 if the episode ended here
    next_obs: np.ndarray
    terminated: bool = False  # safety filter fired: apply the HDRA penalty
    truncated: bool = False   # cut off for another reason: no penalty
    reason: str = ""          # "boundary", "heading" or "pose jump"

    @property
    def done(self):
        return self.terminated or self.truncated


class ResidualController(Controller):
    """
    policy: callable obs -> action. None drives the base controller alone
    (with the safety filter still running).

    While `recovering`, the base controller drives slowly back to the line and no
    transitions are produced. A new episode starts once the car is back inside
    and aligned. If that takes longer than `recovery_timeout`, `needs_help` is
    set and the car stays stopped until reset().

    After each call:
        transition    Transition completed by this call, or None
        observation   latest observation
    """

    def __init__(
        self,
        base: RacelineController,
        policy=None,
        *,
        steer_range: float = 0.15,          # rad, +-
        speed_range=(-0.1, 0.4),            # m/s, (slower, faster)
        track_points: int = 20,             # J
        horizon: float = 6.0,               # m of track ahead in the observation
        reward_scale: float = 10.0,         # lambda
        boundary_margin: float = 0.2,       # m, violation this far inside the edge
        heading_limit: float = 0.6,         # rad, starting heading filter
        heading_step: float = 0.05,         # rad, change per clean lap / violation
        heading_bounds=(0.35, 1.2),         # rad
        recovery_speed: float = 0.6,        # m/s
        recovery_timeout: float = 5.0,      # s
        jump_tolerance: float = 0.5,        # m beyond possible travel = bad pose
        dt: float = 0.13,                   # s, assumed if `elapsed` isn't given
    ):
        self.base = base
        self.policy = policy
        self.line = base.line
        self.car = base.car
        self.steer_range = steer_range
        self.speed_range = speed_range
        self.speed_limit = self.car.v_max + max(speed_range[1], 0.0)
        self.J = track_points
        self.horizon = horizon
        self.reward_scale = reward_scale
        self.edge = self.line.track_width / 2 - boundary_margin
        if self.edge <= 0:
            raise ValueError("boundary_margin leaves no drivable width")
        self.heading_limit = heading_limit  # adapts; deliberately survives reset()
        self.heading_step = heading_step
        self.heading_bounds = heading_bounds
        self.recovery_speed = recovery_speed
        self.recovery_timeout = recovery_timeout
        self.jump_tolerance = jump_tolerance
        self.dt = dt
        self.reset()

    @property
    def observation_size(self):
        return N_CAR + 6 * self.J

    def reset(self):
        """
        Start over (car moved or stopped by hand). Any unfinished transition is
        dropped, so also close the episode in your replay buffer.
        """
        self.base.reset()
        self.recovering = True
        self.needs_help = False
        self.transition = None
        self.observation = None
        self._pending = None   # (obs, action) waiting for its outcome
        self._last_pose = None
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._recovery_time = 0.0
        self._clean_distance = 0.0

    # ── pieces ────────────────────────────────────────────────────────────

    def _offset(self, s):
        """Offset of the reference line from the centreline at arc length s."""
        line = self.line
        return np.interp(np.mod(s, line.length), line.s, line.offsets, period=line.length)

    def _center_error(self):
        return self.base.lateral_error + float(self._offset(self.base.s))

    def _velocities(self, state: VehicleState, elapsed):
        """Lateral speed and yaw rate, differenced from poses if not measured."""
        vy, yaw_rate = state.vy, state.yaw_rate
        if self._last_pose is not None:
            x, y, yaw = self._last_pose
            turn = wrap_angle(state.yaw - yaw)
            heading = yaw + 0.5 * turn
            if vy is None:
                vy = (-np.sin(heading) * (state.x - x)
                      + np.cos(heading) * (state.y - y)) / elapsed
            if yaw_rate is None:
                yaw_rate = turn / elapsed
        return vy or 0.0, yaw_rate or 0.0

    def _track_ahead(self, state: VehicleState):
        line = self.line
        s = self.base.s + self.horizon * np.arange(1, self.J + 1) / self.J
        ref = line.interpolate(s)
        yaw = line.yaw_at(s)
        left_normal = np.column_stack([-np.sin(yaw), np.cos(yaw)])
        offset = self._offset(s)[:, None]
        half = line.track_width / 2
        points = np.vstack([ref,
                            ref + (half - offset) * left_normal,
                            ref - (half + offset) * left_normal])
        c, sn = np.cos(state.yaw), np.sin(state.yaw)
        to_car = np.array([[c, sn], [-sn, c]])
        return (points - (state.x, state.y)) @ to_car.T

    def _observe(self, state, vy, yaw_rate, base_cmd):
        car = self.car
        max_yaw_rate = self.speed_limit * np.tan(car.max_steer) / car.wheelbase
        own = [
            state.speed / self.speed_limit,
            vy / self.speed_limit,
            yaw_rate / max_yaw_rate,
            self.base.lateral_error / (self.line.track_width / 2),
            self.base.heading_error / np.pi,
            base_cmd.steer / car.max_steer,
            base_cmd.speed / self.speed_limit,
            self._prev_action[1],
            self._prev_action[0],
        ]
        track = self._track_ahead(state).ravel() / self.horizon
        return np.clip(np.concatenate([own, track]), -1.0, 1.0).astype(np.float32)

    def _violation(self):
        if abs(self._center_error()) > self.edge:
            return "boundary"
        if abs(self.base.heading_error) > self.heading_limit:
            return "heading"
        return ""

    def _aligned(self):
        # Stricter than the violation test, so episodes don't start on the limit.
        return (abs(self._center_error()) <= 0.7 * self.edge
                and abs(self.base.heading_error) <= 0.5 * self.heading_limit)

    def _adapt_heading(self, change):
        self.heading_limit = float(np.clip(self.heading_limit + change, *self.heading_bounds))

    def _finish_transition(self, obs, jumped):
        prev_obs, action = self._pending
        t = Transition(prev_obs, action, 0.0, obs)
        if jumped:
            t.truncated, t.reason = True, "pose jump"
        elif reason := self._violation():
            t.terminated, t.reason = True, reason
            if reason == "boundary":
                self._adapt_heading(-self.heading_step)
        else:
            t.reward = float(self.reward_scale * self.base.ds)
            self._clean_distance += self.base.ds
            if self._clean_distance >= self.line.length:
                self._clean_distance -= self.line.length
                self._adapt_heading(self.heading_step)
        if t.done:
            self._pending = None
            self.recovering = True
            self._recovery_time = 0.0
            self._prev_action = np.zeros(2, dtype=np.float32)
        return t

    # ── control step ──────────────────────────────────────────────────────

    def __call__(self, state: VehicleState, elapsed: float = None) -> Command:
        elapsed = self.dt if elapsed is None else max(float(elapsed), 1e-3)
        base_cmd = self.base(state, elapsed=elapsed)  # for the current state

        jumped = False
        if self._last_pose is not None:
            moved = np.hypot(state.x - self._last_pose[0], state.y - self._last_pose[1])
            jumped = moved > self.speed_limit * elapsed + self.jump_tolerance
        vy, yaw_rate = (0.0, 0.0) if jumped else self._velocities(state, elapsed)
        self._last_pose = (state.x, state.y, state.yaw)
        obs = self._observe(state, vy, yaw_rate, base_cmd)
        self.observation = obs

        self.transition = None
        if self._pending is not None:
            self.transition = self._finish_transition(obs, jumped)
        elif self.recovering and not jumped and not self.needs_help:
            if self._aligned():
                self.recovering = False
                self._clean_distance = 0.0

        if self.recovering:
            self._recovery_time += elapsed
            self.needs_help |= self._recovery_time > self.recovery_timeout
            speed = 0.0 if self.needs_help else min(base_cmd.speed, self.recovery_speed)
            cmd = Command(speed=speed, steer=base_cmd.steer)
        else:
            action = np.zeros(2) if self.policy is None else self.policy(obs)
            action = np.asarray(action, dtype=np.float32).reshape(2)
            if not np.all(np.isfinite(action)):
                action = np.zeros(2)
            action = np.clip(action, -1.0, 1.0).astype(np.float32)
            slower, faster = self.speed_range
            dv = action[0] * (faster if action[0] >= 0 else -slower)
            speed = np.clip(base_cmd.speed + dv, 0.0, self.speed_limit)
            steer = np.clip(base_cmd.steer + action[1] * self.steer_range,
                            -self.car.max_steer, self.car.max_steer)
            cmd = Command(speed=float(speed), steer=float(steer))
            self._pending = (obs, action)
            self._prev_action = action

        self.base.override_last(cmd)
        return cmd
