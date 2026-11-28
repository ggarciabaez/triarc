"""
track.py — Metric F1Tenth track geometry, racing line, velocity profile, and 3D mesh builders.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple, Union

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import LinearRing, MultiLineString, Point, Polygon
from shapely.ops import linemerge
from skimage.morphology import skeletonize
from modules.utilities import CarParams


def multilinestring_to_linearring(geom) -> LinearRing:
    if isinstance(geom, MultiLineString):
        merged = linemerge(geom)
    else:
        merged = geom

    if merged.geom_type != "LineString":
        coords = []
        for line in geom.geoms:
            coords.extend(line.coords)
    else:
        coords = list(merged.coords)

    if coords[0] != coords[-1]:
        coords.append(coords[0])

    return LinearRing(coords)


def _order_points(points: np.ndarray, k_search: int = 6) -> np.ndarray:
    points = points.copy().astype(float)
    path = [points[0]]
    used = {0}
    tree = cKDTree(points)

    for _ in range(len(points) - 1):
        _, idxs = tree.query(path[-1], k=min(k_search, len(points)))
        for idx in np.atleast_1d(idxs):
            if idx not in used:
                path.append(points[idx])
                used.add(int(idx))
                break

    return np.array(path)


def _resample_ring(ring: LinearRing, n_points: int) -> np.ndarray:
    s_targets = np.linspace(0, ring.length, n_points, endpoint=False)
    return np.array([ring.interpolate(s).coords[0] for s in s_targets])


@dataclass
class VelocityProfile:
    v:         np.ndarray   # (N,) m/s
    s:         np.ndarray   # (N,) m
    distances: np.ndarray   # (N,) m

    @property
    def lap_time(self) -> float:
        v_avg = 0.5 * (self.v + np.roll(self.v, -1))
        return float(np.sum(self.distances / np.maximum(v_avg, 1e-6)))

    def at(self, s: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        total_len = self.s[-1] + self.distances[-1]
        s_wrapped = np.asarray(s) % total_len
        s_ext = np.append(self.s, total_len)
        v_ext = np.append(self.v, self.v[0])
        res = np.interp(s_wrapped, s_ext, v_ext)
        return float(res) if np.ndim(s) == 0 else res


class Raceline:
    """
    Parameterized closed curve on a track in right-handed 2D/3D metric coordinates:
      - s : arc-length parameter (m)
      - d : signed lateral offset (m), d > 0 is LEFT of travel direction (+Z up)
    """

    def __init__(
        self,
        points: np.ndarray,
        offsets: Optional[np.ndarray] = None,
        track_width: float = 1.5,
        curv_sigma: float = 2.0,
    ):
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(f"points must be (N,2), got {pts.shape}")

        self._ring       = LinearRing(pts)
        self._points     = pts
        self._tree       = cKDTree(pts)
        self.offsets     = np.zeros(len(pts)) if offsets is None else np.asarray(offsets, float)
        self.track_width = track_width
        self.curv_sigma  = curv_sigma

        closed        = np.vstack([pts, pts[0]])
        seg_lens      = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        self._s       = np.concatenate([[0.0], np.cumsum(seg_lens[:-1])])
        self._ds      = self._s[1] - self._s[0] if len(self._s) > 1 else 1.0
        self._length  = float(seg_lens.sum())
        self._s_ext   = np.append(self._s, self._length)
        self._pts_ext = closed

        self.tangents:  np.ndarray = None
        self.normals:   np.ndarray = None
        self.yaws:      np.ndarray = None
        self.curvature: np.ndarray = None
        self._compute_frenet_basis()

        self.vprof: Optional[VelocityProfile] = None

    @property
    def points(self) -> np.ndarray:
        return self._points

    @property
    def s(self) -> np.ndarray:
        return self._s

    @property
    def ds(self) -> float:
        return self._ds

    @property
    def length(self) -> float:
        return self._length

    @property
    def n_pts(self) -> int:
        return len(self._points)

    @property
    def ring(self) -> LinearRing:
        return self._ring

    def points_3d(self, z: float = 0.0, close: bool = True) -> np.ndarray:
        """Return (N, 3) or (N+1, 3) points at height z for Rerun 3D logging."""
        pts = np.vstack([self._points, self._points[0]]) if close else self._points
        zs = np.full((len(pts), 1), z, dtype=float)
        return np.hstack([pts, zs])

    def _compute_frenet_basis(self):
        p = self._points
        dp = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
        norms = np.linalg.norm(dp, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)

        self.tangents = dp / norms
        # Left normal in right-handed Z-up frame: (-ty, tx)
        self.normals  = np.column_stack([-self.tangents[:, 1], self.tangents[:, 0]])

        raw_yaw = np.arctan2(self.tangents[:, 1], self.tangents[:, 0])
        self.yaws = np.unwrap(raw_yaw)
        # Close the loop: continue from the last yaw to the first (a full turn later).
        closing = self.yaws[0] - self.yaws[-1]
        closing = np.arctan2(np.sin(closing), np.cos(closing))
        self._yaws_ext = np.append(self.yaws, self.yaws[-1] + closing)

        self.curvature = np.gradient(self.yaws, self._ds)
        if self.curv_sigma > 0:
            self.curvature = gaussian_filter1d(self.curvature, sigma=self.curv_sigma, mode="wrap")

    def interpolate(self, s: Union[float, np.ndarray], normalized: bool = False) -> np.ndarray:
        s_arr = np.asarray(s, dtype=float)
        if normalized:
            s_arr = s_arr * self._length
        s_mod = s_arr % self._length

        xs = np.interp(s_mod, self._s_ext, self._pts_ext[:, 0])
        ys = np.interp(s_mod, self._s_ext, self._pts_ext[:, 1])

        if np.ndim(s) == 0:
            return np.array([float(xs), float(ys)])
        return np.column_stack([xs, ys])

    def yaw_at(self, s: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        s_mod = np.asarray(s, dtype=float) % self._length
        yaws_unwrapped = np.interp(s_mod, self._s_ext, self._yaws_ext)
        yaws = (yaws_unwrapped + np.pi) % (2 * np.pi) - np.pi
        return float(yaws) if np.ndim(s) == 0 else yaws

    def tangent_at(self, s: Union[float, np.ndarray]) -> np.ndarray:
        idx = np.round((np.asarray(s) % self._length) / self._ds).astype(int) % self.n_pts
        return self.tangents[idx]

    def normal_at(self, s: Union[float, np.ndarray]) -> np.ndarray:
        idx = np.round((np.asarray(s) % self._length) / self._ds).astype(int) % self.n_pts
        return self.normals[idx]

    def curvature_at(self, s: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        idx = np.round((np.asarray(s) % self._length) / self._ds).astype(int) % self.n_pts
        res = self.curvature[idx]
        return float(res) if np.ndim(s) == 0 else res

    def get_nearest_idx(self, pt: Iterable[float]) -> int:
        _, idx = self._tree.query(np.asarray(pt, dtype=float)[:2])
        return int(idx)

    def world_to_frenet(self, x: float, y: float) -> Tuple[float, float]:
        p = np.array([x, y], dtype=float)
        _, idx = self._tree.query(p)
        closest = self._points[idx]
        diff = p - closest
        ds_local = float(np.dot(diff, self.tangents[idx]))
        s = (self._s[idx] + ds_local) % self._length
        d = float(np.dot(diff, self.normals[idx]))
        return s, d

    def world_to_frenet_batch(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts_2d = pts[:, :2]
        _, idxs = self._tree.query(pts_2d)
        closest = self._points[idxs]
        diff = pts_2d - closest

        ds_local = np.einsum("ij,ij->i", diff, self.tangents[idxs])
        s = (self._s[idxs] + ds_local) % self._length
        d = np.einsum("ij,ij->i", diff, self.normals[idxs])
        yaw_ref = (self.yaws[idxs] + np.pi) % (2 * np.pi) - np.pi
        return s, d, yaw_ref

    def frenet_to_world(self, s: float, d: float) -> np.ndarray:
        s_mod = float(s) % self._length
        return self.interpolate(s_mod) + d * self.normal_at(s_mod)

    def get_reference_horizon(
        self,
        x: float,
        y: float,
        horizon_steps: int,
        dt: float,
        default_speed: float = 4.0,
    ) -> np.ndarray:
        """Return (horizon_steps, 4) array of [x_ref, y_ref, yaw_ref, v_ref]."""
        s_curr, _ = self.world_to_frenet(x, y)
        s_steps = np.empty(horizon_steps, dtype=float)
        v_steps = np.empty(horizon_steps, dtype=float)

        s_k = s_curr
        for k in range(horizon_steps):
            v_k = self.vprof.at(s_k) if self.vprof is not None else default_speed
            s_k = (s_k + v_k * dt) % self._length
            s_steps[k] = s_k
            v_steps[k] = v_k

        xy_ref = self.interpolate(s_steps)
        yaw_ref = self.yaw_at(s_steps)
        return np.column_stack([xy_ref[:, 0], xy_ref[:, 1], yaw_ref, v_steps])

    def apply_offsets(self, offsets: np.ndarray) -> "Raceline":
        offsets = np.asarray(offsets, float)
        if offsets.shape != (self.n_pts,):
            offsets = np.interp(
                np.linspace(0, 1, self.n_pts),
                np.linspace(0, 1, len(offsets)),
                offsets,
            )
        new_pts = self._points + offsets[:, None] * self.normals
        return Raceline(new_pts, offsets=offsets, track_width=self.track_width, curv_sigma=self.curv_sigma)

    def get_vprof(self, car: CarParams) -> VelocityProfile:
        curv = np.maximum(np.abs(self.curvature), 1e-6)
        v_lat = np.minimum(car.v_max, np.sqrt(car.a_lat / curv))

        closed = np.vstack([self._points, self._points[0]])
        distances = np.linalg.norm(np.diff(closed, axis=0), axis=1)

        def forward_pass(v0: float) -> np.ndarray:
            v = np.empty_like(v_lat)
            v[0] = min(v0, v_lat[0])
            for i in range(1, len(v)):
                v[i] = min(v_lat[i], np.sqrt(v[i - 1] ** 2 + 2 * car.a_lon * distances[i - 1]))
            return v

        def backward_pass(v_fwd: np.ndarray) -> np.ndarray:
            v = np.empty_like(v_fwd)
            v[-1] = v_fwd[-1]
            for i in range(len(v) - 2, -1, -1):
                v[i] = min(v_fwd[i], np.sqrt(v[i + 1] ** 2 + 2 * car.a_brk * distances[i]))
            return v

        v_fwd = forward_pass(v_lat[0])
        v_bwd = backward_pass(v_fwd)
        v_fwd = forward_pass(v_bwd[0])
        v_bwd = backward_pass(v_fwd)

        self.vprof = VelocityProfile(v=v_bwd, s=self._s, distances=distances)
        return self.vprof


class Track:
    """
    Metric track geometry with 3D ribbon mesh generation for Rerun.
    """

    def __init__(
        self,
        centerline: Raceline,
        track_img: Optional[np.ndarray] = None,
        track_width: float = 1.6,
        px2m_ratio: float = 0.05,
    ):
        self.centerline  = centerline
        self.track_img   = track_img
        self.track_width = track_width
        self.px2m_ratio  = px2m_ratio
        self.rmean = None
        self._inner, self._outer = self._build_boundaries()
        self._boundary_polygon   = Polygon(self._outer).difference(Polygon(self._inner))

    @classmethod
    def from_oval(
        cls,
        radius_x: float = 12.0,
        radius_y: float = 7.0,
        track_width: float = 1.6,
        n_pts: int = 400,
        chicane: bool = True,
    ) -> "Track":
        """Generate a metric F1Tenth circuit (~65m length) centered around origin."""
        theta = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
        r_mod = 1.8 * np.sin(3 * theta) + 1.1 * np.cos(2 * theta) if chicane else 0.0
        xs = (radius_x + r_mod) * np.cos(theta)
        ys = (radius_y + r_mod) * np.sin(theta)
        ring = LinearRing(np.column_stack([xs, ys]))
        pts = _resample_ring(ring, n_pts)
        cl = Raceline(pts, track_width=track_width, curv_sigma=2.0)
        return cls(cl, track_img=None, track_width=track_width, px2m_ratio=1.0)

    @classmethod
    def from_image(
        cls,
        img_path:    str,
        negate:      bool  = True,
        blurred:     bool  = False,
        blur_krnl:   int   = 151,
        close_krnl:  int   = 7,
        px2m_ratio:  float = 0.05,
        track_width: float = 1.6,
        n_pts:       int   = 400,
        curv_sigma:  float = 2.0,
        shift = lambda x: np.fliplr(x.T),
    ) -> "Track":
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")

        if blurred:
            _, binary = cv2.threshold(
                img, 127, 255, cv2.THRESH_BINARY_INV if negate else cv2.THRESH_BINARY
            )
            kernel       = np.ones((close_krnl, close_krnl), np.uint8)
            filled       = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            blurred_img  = cv2.GaussianBlur(filled, (blur_krnl, blur_krnl), 0)
            track_binary = cv2.threshold(blurred_img, 128, 255, cv2.THRESH_BINARY)[1] > 0
        else:
            track_binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)[1]
            if negate:
                track_binary = 255 - track_binary

        sk   = skeletonize(track_binary).astype(np.uint8) * 255
        raw  = _order_points(np.argwhere(shift(sk))) * px2m_ratio
        # Center coordinates around (0, 0) for clean 3D viewport navigation
        rmean = np.mean(raw, axis=0)
        raw -= rmean
        ring = LinearRing(raw).simplify(px2m_ratio * 1.5)

        pts  = _resample_ring(ring, n_pts)
        cl   = Raceline(pts, track_width=track_width, curv_sigma=curv_sigma)
        out = cls(cl, track_img=track_binary, track_width=track_width, px2m_ratio=px2m_ratio)
        out.rmean = rmean
        return out

    def _build_boundaries(self, join: str = "round") -> Tuple[LinearRing, LinearRing]:
        hw = self.track_width / 2.0
        inner = multilinestring_to_linearring(self.centerline.ring.offset_curve(-hw, join_style=join))
        outer = multilinestring_to_linearring(self.centerline.ring.offset_curve(hw, join_style=join))
        return inner, outer

    def to_mesh_3d(self, z: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Build a closed 3D triangle mesh of the asphalt ribbon along the centerline normals.

        Returns
        -------
        vertices   : (2*N, 3) float32 vertex positions
        triangles  : (2*N, 3) int32 triangle indices
        left_edge  : (N+1, 3) float32 left boundary strip
        right_edge : (N+1, 3) float32 right boundary strip
        """
        n = self.centerline.n_pts
        hw = self.track_width / 2.0
        pts = self.centerline.points
        nrms = self.centerline.normals

        left_2d = pts + hw * nrms
        right_2d = pts - hw * nrms

        left_3d = np.column_stack([left_2d, np.full(n, z)])
        right_3d = np.column_stack([right_2d, np.full(n, z)])

        # Interleave vertices: [L_0, R_0, L_1, R_1, ...]
        vertices = np.empty((2 * n, 3), dtype=np.float32)
        vertices[0::2] = left_3d
        vertices[1::2] = right_3d

        triangles = []
        for i in range(n):
            i_next = (i + 1) % n
            l0, r0 = 2 * i, 2 * i + 1
            l1, r1 = 2 * i_next, 2 * i_next + 1
            triangles.append([l0, r0, l1])
            triangles.append([r0, r1, l1])

        left_closed = np.vstack([left_3d, left_3d[0]]).astype(np.float32)
        right_closed = np.vstack([right_3d, right_3d[0]]).astype(np.float32)

        return vertices, np.array(triangles, dtype=np.int32), left_closed, right_closed

    def in_bounds(self, x: float, y: float) -> bool:
        _, d = self.centerline.world_to_frenet(x, y)
        return abs(d) <= (self.track_width * 0.5)

    def in_bounds_batch(self, pts: np.ndarray, margin: float = 0.0) -> np.ndarray:
        _, d, _ = self.centerline.world_to_frenet_batch(pts)
        return np.abs(d) <= (self.track_width * 0.5 - margin)

    def make_raceline(self, offsets: Optional[np.ndarray] = None) -> Raceline:
        if offsets is None:
            return Raceline(
                self.centerline.points.copy(),
                track_width=self.track_width,
                curv_sigma=self.centerline.curv_sigma,
            )
        return self.centerline.apply_offsets(offsets)

    def set_start(self, pt: Optional[Iterable[float]] = None, track_dir: str = "ccw"):
        cl = self.centerline
        ccw = cl.ring.is_ccw

        if (track_dir == "ccw") != ccw:
            new_pts = cl.points[::-1].copy()
            self.centerline = Raceline(new_pts, track_width=self.track_width, curv_sigma=cl.curv_sigma)
            cl = self.centerline

        if pt is not None:
            idx = cl.get_nearest_idx(pt)
            if idx != 0:
                new_pts = np.roll(cl.points, -idx, axis=0)
                self.centerline = Raceline(new_pts, track_width=self.track_width, curv_sigma=cl.curv_sigma)

        self._inner, self._outer = self._build_boundaries()
        self._boundary_polygon   = Polygon(self._outer).difference(Polygon(self._inner))

    @property
    def length(self) -> float:
        return self.centerline.length
