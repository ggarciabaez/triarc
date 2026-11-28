"""
Linear time-varying MPC on a metric Raceline, solved with OSQP.

Model: kinematic bicycle, state [x, y, yaw], input [speed, steer]. Speed is an
input because that is what the VESC accepts; acceleration and steering rate are
limits on how fast the inputs may change.

Each call:
  1. roll the state forward over `delay` using the commands still in flight
  2. roll the previous plan out from there and linearize the model around it
  3. solve a QP for the inputs that best track the raceline
"""
import time
from dataclasses import dataclass

import numpy as np
import osqp
from scipy import sparse

from modules.track import Raceline
from modules.utilities import CarParams

from .base import Command, VehicleState
from .tracking import RacelineController, wrap_angle

NX, NU = 3, 2


@dataclass
class MPCWeights:
    lateral: float = 3.0      # error across the line [1/m^2]
    lag: float = 2.0          # error along the line [1/m^2]
    yaw: float = 4.0          # heading error [1/rad^2]
    speed: float = 4.0        # distance from the profile speed
    steer: float = 0.5        # distance from the curvature feedforward
    speed_rate: float = 1.0   # change between consecutive inputs
    steer_rate: float = 20.0  # lower is sharper but oscillates if `delay` is wrong
    terminal: float = 3.0     # multiplier on the last state
    corridor: float = 1000.0  # penalty for leaving the track corridor


def step_model(x, u, dt, wheelbase):
    """Midpoint-integrated kinematic bicycle."""
    yaw_rate = u[0] * np.tan(u[1]) / wheelbase
    mid = x[2] + 0.5 * dt * yaw_rate
    return np.array([x[0] + dt * u[0] * np.cos(mid),
                     x[1] + dt * u[0] * np.sin(mid),
                     x[2] + dt * yaw_rate])


def linearize(x, u, dt, wheelbase):
    """A, B, c such that step_model(x', u') ~= A x' + B u' + c near (x, u)."""
    v, delta = u
    dw_dv = np.tan(delta) / wheelbase
    dw_dd = v / (wheelbase * np.cos(delta) ** 2)
    mid = x[2] + 0.5 * dt * v * dw_dv
    c, s = np.cos(mid), np.sin(mid)

    A = np.eye(NX)
    A[0, 2] = -dt * v * s
    A[1, 2] = dt * v * c

    B = np.array([
        [dt * c - dt * v * s * 0.5 * dt * dw_dv, -dt * v * s * 0.5 * dt * dw_dd],
        [dt * s + dt * v * c * 0.5 * dt * dw_dv,  dt * v * c * 0.5 * dt * dw_dd],
        [dt * dw_dv,                              dt * dw_dd],
    ])
    return A, B, step_model(x, u, dt, wheelbase) - A @ x - B @ u


class _Pattern:
    """A sparse matrix with a fixed structure, so OSQP can update it in place."""

    def __init__(self, rows, cols, shape):
        order = sparse.csc_matrix(
            (np.arange(1, len(rows) + 1, dtype=float), (rows, cols)), shape=shape)
        order.sort_indices()
        self.perm = order.data.astype(int) - 1
        self.template = order

    def data(self, values):
        return np.asarray(values, dtype=float)[self.perm]

    def matrix(self, values):
        m = self.template.copy()
        m.data = self.data(values)
        return m


class MPCController(RacelineController):
    """
    After each call, besides the RacelineController attributes:
        plan        (N+1, 3) predicted [x, y, yaw]
        reference   (N, 3) reference [x, y, yaw] being tracked
        status      OSQP status string
        solve_time  seconds spent in the last call
    """

    def __init__(
        self,
        raceline: Raceline,
        car: CarParams = None,
        horizon: int = 12,
        dt: float = 0.13,             # s, prediction step
        delay: float = 0.1,           # s, from pose measurement to command taking effect
        weights: MPCWeights = None,
        corridor_margin: float = 0.2, # m, kept between the car's centre and the edge
        speed_scale: float = 1.0,
        max_lateral: float = None,
        time_limit: float = 0.05,     # s, solver cut-off
    ):
        self.N = int(horizon)
        self.dt = dt
        self.delay = delay
        self.w = weights or MPCWeights()
        self.corridor = max(raceline.track_width / 2 - corridor_margin, 0.05)
        self.time_limit = time_limit
        self._solver = None
        super().__init__(raceline, car, speed_scale, max_lateral)
        self._build_structure()

    def reset(self):
        super().reset()
        self._prev = None    # last command sent
        self._history = []   # [[seconds since sent, command], ...] oldest first
        self._inputs = None  # (N, 2) last solution
        self.plan = None
        self.reference = None
        self.status = ""
        self.solve_time = 0.0

    # ── QP layout ─────────────────────────────────────────────────────────
    #   z = [x_0 .. x_N,  u_0 .. u_N-1,  slack_1 .. slack_N]

    def _ix(self, k):
        return NX * k

    def _iu(self, k):
        return NX * (self.N + 1) + NU * k

    def _islack(self, k):  # k = 1..N
        return NX * (self.N + 1) + NU * self.N + (k - 1)

    def _build_structure(self):
        N = self.N
        self.nz = NX * (N + 1) + NU * N + N

        # Cost, upper triangle only. The order here must match _cost().
        rows, cols = [], []
        def add(r, c):
            rows.append(r)
            cols.append(c)
        for k in range(1, N + 1):
            i = self._ix(k)
            for r, c in ((0, 0), (0, 1), (1, 1), (2, 2)):
                add(i + r, i + c)
        for k in range(N):
            for j in range(NU):
                add(self._iu(k) + j, self._iu(k) + j)
        for k in range(N - 1):
            for j in range(NU):
                add(self._iu(k) + j, self._iu(k + 1) + j)
        for k in range(1, N + 1):
            add(self._islack(k), self._islack(k))
        self._P = _Pattern(rows, cols, (self.nz, self.nz))

        # Constraints. The order here must match _constraints().
        rows, cols = [], []
        for j in range(NX):                       # initial state
            add(j, self._ix(0) + j)
        r0 = NX
        for k in range(N):                        # dynamics
            for r in range(NX):
                add(r0 + r, self._ix(k + 1) + r)
                for c in range(NX):
                    add(r0 + r, self._ix(k) + c)
                for c in range(NU):
                    add(r0 + r, self._iu(k) + c)
            r0 += NX
        for k in range(N):                        # input bounds
            for j in range(NU):
                add(r0, self._iu(k) + j)
                r0 += 1
        for k in range(N):                        # input rates
            for j in range(NU):
                add(r0, self._iu(k) + j)
                if k > 0:
                    add(r0, self._iu(k - 1) + j)
                r0 += 1
        for k in range(1, N + 1):                 # soft corridor
            for _ in range(2):
                add(r0, self._ix(k))
                add(r0, self._ix(k) + 1)
                add(r0, self._islack(k))
                r0 += 1
        for k in range(1, N + 1):                 # slack >= 0
            add(r0, self._islack(k))
            r0 += 1
        self.nc = r0
        self._A = _Pattern(rows, cols, (self.nc, self.nz))

    def _cost(self, ref, u_ref, prev):
        N, w = self.N, self.w
        q = np.zeros(self.nz)
        P = []
        for k in range(1, N + 1):
            scale = w.terminal if k == N else 1.0
            x_ref, y_ref, yaw_ref = ref[k - 1]
            c, s = np.cos(yaw_ref), np.sin(yaw_ref)
            R = np.array([[c, -s], [s, c]])
            Qp = 2 * scale * R @ np.diag([w.lag, w.lateral]) @ R.T
            Qy = 2 * scale * w.yaw
            P += [Qp[0, 0], Qp[0, 1], Qp[1, 1], Qy]
            i = self._ix(k)
            q[i:i + 2] = -Qp @ [x_ref, y_ref]
            q[i + 2] = -Qy * yaw_ref

        R = 2 * np.array([w.speed, w.steer])
        Rd = 2 * np.array([w.speed_rate, w.steer_rate])
        for k in range(N):
            n_diffs = 2 if k < N - 1 else 1  # rate terms that involve u_k
            P += list(R + n_diffs * Rd)
            i = self._iu(k)
            q[i:i + NU] = -R * u_ref[k]
        q[self._iu(0):self._iu(0) + NU] -= Rd * prev
        P += list(np.tile(-Rd, N - 1))
        P += [2 * w.corridor] * N
        q[self._islack(1):] = w.corridor
        return self._P.data(P), q

    def _constraints(self, x0, nominal_x, nominal_u, ref, offsets, prev, elapsed):
        N, car = self.N, self.car
        A, lo, hi = [], [], []

        A += [1.0] * NX
        lo += list(x0)
        hi += list(x0)

        for k in range(N):
            Ak, Bk, ck = linearize(nominal_x[k], nominal_u[k], self.dt, car.wheelbase)
            for r in range(NX):
                A += [1.0, *(-Ak[r]), *(-Bk[r])]
            lo += list(ck)
            hi += list(ck)

        for _ in range(N):
            A += [1.0, 1.0]
            lo += [0.0, -car.max_steer]
            hi += [car.v_max, car.max_steer]

        for k in range(N):
            step = elapsed if k == 0 else self.dt
            down = np.array([-car.a_brk, -car.max_steer_rate]) * step
            up = np.array([car.a_lon, car.max_steer_rate]) * step
            if k == 0:
                A += [1.0, 1.0]
                down, up = down + prev, up + prev
            else:
                A += [1.0, -1.0, 1.0, -1.0]
            lo += list(down)
            hi += list(up)

        for k in range(N):
            x_ref, y_ref, yaw_ref = ref[k]
            nx, ny = -np.sin(yaw_ref), np.cos(yaw_ref)  # left normal
            centre = nx * x_ref + ny * y_ref - offsets[k]
            # n.p - slack <= upper edge   and   n.p + slack >= lower edge
            A += [nx, ny, -1.0, nx, ny, 1.0]
            lo += [-np.inf, centre - self.corridor]
            hi += [centre + self.corridor, np.inf]

        A += [1.0] * N
        lo += [0.0] * N
        hi += [np.inf] * N
        return self._A.data(A), np.array(lo), np.array(hi)

    # ── pieces of one control step ────────────────────────────────────────

    def _shifted_inputs(self, elapsed):
        """Previous solution, advanced by the time that has passed."""
        t = np.arange(self.N) * self.dt
        return np.column_stack(
            [np.interp(t + elapsed, t, self._inputs[:, j]) for j in range(NU)])

    def _reference(self, s0, speed):
        """
        Reference states, line offsets from the centreline, and reference inputs,
        spaced by how far the car can actually get in each step.
        """
        line, car = self.line, self.car
        s, v = s0, speed
        s_ref, v_ref = np.empty(self.N), np.empty(self.N)
        for k in range(self.N):
            target = min(line.vprof.at(s) * self.speed_scale, car.v_max)
            v = np.clip(target, v - car.a_brk * self.dt, v + car.a_lon * self.dt)
            s += v * self.dt
            s_ref[k] = s
            v_ref[k] = min(line.vprof.at(s) * self.speed_scale, car.v_max)

        s_prev = np.concatenate([[s0], s_ref[:-1]])
        kappa = np.interp(s_prev % line.length, line.s, line.curvature, period=line.length)
        steer = np.clip(np.arctan(car.wheelbase * kappa), -car.max_steer, car.max_steer)
        offsets = np.interp(s_ref % line.length, line.s, line.offsets, period=line.length)
        ref = np.column_stack([line.interpolate(s_ref), line.yaw_at(s_ref)])
        return ref, offsets, np.column_stack([v_ref, steer])

    def _compensate_delay(self, x):
        """
        Where the car will be when the next command takes effect. A command sent
        `age` seconds ago takes effect `delay - age` seconds from now.
        """
        if self.delay <= 0:
            return x
        starts = [self.delay - age for age, _ in self._history] or [0.0]
        commands = [cmd for _, cmd in self._history] or [self._prev]
        starts[0] = min(starts[0], 0.0)  # nothing older is known
        for start, end, cmd in zip(starts, starts[1:] + [self.delay], commands):
            duration = min(end, self.delay) - max(start, 0.0)
            if duration > 0:
                x = step_model(x, cmd, duration, self.car.wheelbase)
        return x

    def _send(self, cmd):
        """Record the command being returned."""
        self._prev = cmd
        self._history.append([0.0, cmd])
        # Drop commands already superseded by a newer one that is in effect.
        while len(self._history) > 1 and self._history[1][0] >= self.delay:
            self._history.pop(0)
        return Command(speed=float(cmd[0]), steer=float(cmd[1]))

    def _solve(self, P, q, A, lo, hi):
        if self._solver is None:
            self._solver = osqp.OSQP()
            P_full, A_full = self._P.template.copy(), self._A.template.copy()
            P_full.data, A_full.data = P, A
            self._solver.setup(P_full, q, A_full, lo, hi, verbose=False,
                               eps_abs=1e-4, eps_rel=1e-4, max_iter=4000,
                               time_limit=self.time_limit, polishing=False)
        else:
            self._solver.update(q=q, l=lo, u=hi, Px=P, Ax=A)
        return self._solver.solve(raise_error=False)

    def __call__(self, state: VehicleState, elapsed: float = None) -> Command:
        """
        elapsed: seconds since the previous call (default: dt). Pass the real
        value when calling faster or slower than the prediction step.
        """
        start = time.perf_counter()
        car = self.car
        elapsed = self.dt if elapsed is None else max(float(elapsed), 1e-3)
        self._update_tracking(state)
        for entry in self._history:
            entry[0] += elapsed
        if self._prev is None:
            self._prev = np.array([np.clip(state.speed, 0.0, car.v_max), 0.0])
        # An overridden command may exceed this controller's limits; the QP's rate
        # constraints need a starting point inside them.
        prev = np.clip(self._prev, [0.0, -car.max_steer], [car.v_max, car.max_steer])

        if self.off_track:
            self._inputs = None
            self.status = "off track"
            self.plan = self.reference = None
            self.solve_time = time.perf_counter() - start
            return self._send(np.array([0.0, prev[1]]))

        # 1. delay compensation
        x0 = np.array([state.x, state.y, state.yaw], dtype=float)
        x0 = self._compensate_delay(x0)

        # 2. nominal trajectory and reference
        s0, _ = self.line.world_to_frenet(x0[0], x0[1])
        ref, offsets, u_ref = self._reference(s0, float(prev[0]))
        nominal_u = u_ref if self._inputs is None else self._shifted_inputs(elapsed)
        nominal_x = np.empty((self.N + 1, NX))
        nominal_x[0] = x0
        for k in range(self.N):
            nominal_x[k + 1] = step_model(nominal_x[k], nominal_u[k], self.dt, car.wheelbase)
        # Express reference headings on the same branch as the predicted ones.
        ref[:, 2] = nominal_x[1:, 2] + wrap_angle(ref[:, 2] - nominal_x[1:, 2])

        # 3. solve
        P, q = self._cost(ref, u_ref, prev)
        A, lo, hi = self._constraints(x0, nominal_x, nominal_u, ref, offsets, prev, elapsed)
        res = self._solve(P, q, A, lo, hi)
        self.status = res.info.status
        self.reference = ref

        if self.status in ("solved", "solved inaccurate"):
            z = res.x
            self.plan = z[:NX * (self.N + 1)].reshape(-1, NX)
            u0 = self._iu(0)
            self._inputs = z[u0:u0 + NU * self.N].reshape(-1, NU).copy()
            cmd = self._inputs[0].copy()
        else:
            # No usable solution: brake gently along the last steering command.
            self._inputs = None
            self.plan = None
            cmd = np.array([prev[0] - car.a_brk * elapsed, prev[1]])

        # The solver meets limits only to its tolerance.
        cmd = np.clip(cmd, [0.0, -car.max_steer], [car.v_max, car.max_steer])
        self.solve_time = time.perf_counter() - start
        return self._send(cmd)

    def override_last(self, command):
        cmd = np.array([command.speed, command.steer], dtype=float)
        self._prev = cmd
        if self._history:
            self._history[-1][1] = cmd
