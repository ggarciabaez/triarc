from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple
import numpy as np
from numba import njit
from spatialmath import SE2

@njit(fastmath=True, cache=True)
def bresenham(x0: int, y0: int, x1: int, y1: int) -> Iterable[Tuple[int, int]]:
    dx = abs(x1 - x0)
    sx = 1 if x0 < x1 else -1
    dy = -abs(y1 - y0)
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    while True:
        yield x, y
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy


class OccupancyGrid2D:
    def __init__(
        self,
        resolution: float = 0.05,
        init_size_m: float = 40.0,
        hit_logodds: float = 0.85,
        miss_logodds: float = -0.4,
        clip_abs_logodds: float = 8.0,
    ) -> None:
        self.resolution = float(resolution)
        self.hit_logodds = float(hit_logodds)
        self.miss_logodds = float(miss_logodds)
        self.clip_abs_logodds = float(clip_abs_logodds)

        size_cells = max(16, int(np.ceil(init_size_m / self.resolution)))
        self.logodds = np.zeros((size_cells, size_cells), dtype=np.float32)
        half = 0.5 * size_cells * self.resolution
        self.origin_xy = np.array([-half, -half], dtype=np.float64)

    @property
    def shape(self) -> Tuple[int, int]:
        return self.logodds.shape

    def reset(self, init_size_m: float | None = None) -> None:
        size_m = init_size_m if init_size_m is not None else self.logodds.shape[0] * self.resolution
        size_cells = max(16, int(np.ceil(size_m / self.resolution)))
        self.logodds = np.zeros((size_cells, size_cells), dtype=np.float32)
        half = 0.5 * size_cells * self.resolution
        self.origin_xy = np.array([-half, -half], dtype=np.float64)

    def world_to_grid(self, points_xy: np.ndarray) -> np.ndarray:
        points = np.asarray(points_xy, dtype=np.float64)
        return np.floor((points - self.origin_xy[None, :]) / self.resolution).astype(np.int32)

    def _expand_to_fit(self, points_xy: np.ndarray, pad_cells: int = 8) -> None:
        if points_xy.size == 0:
            return
        ij = self.world_to_grid(points_xy)
        min_ij = np.min(ij, axis=0)
        max_ij = np.max(ij, axis=0)
        h, w = self.logodds.shape

        add_left = max(0, -(int(min_ij[0]) - pad_cells))
        add_bottom = max(0, -(int(min_ij[1]) - pad_cells))
        add_right = max(0, (int(max_ij[0]) + pad_cells) - (w - 1))
        add_top = max(0, (int(max_ij[1]) + pad_cells) - (h - 1))

        if add_left == add_bottom == add_right == add_top == 0:
            return

        self.logodds = np.pad(
            self.logodds,
            ((add_bottom, add_top), (add_left, add_right)),
            mode="constant",
            constant_values=0.0,
        )
        self.origin_xy[0] -= add_left * self.resolution
        self.origin_xy[1] -= add_bottom * self.resolution

    def update_scan(
        self,
        scan_sensor: np.ndarray,
        T_world_sensor: SE2,
        point_stride: int = 2,
        max_range: float | None = None,
    ) -> None:
        scan = np.asarray(scan_sensor, dtype=np.float64)
        if scan.size == 0:
            return
        if point_stride > 1:
            scan = scan[::point_stride]
        if scan.size == 0:
            return

        sensor_pose = T_world_sensor.xyt()
        sensor_xy = sensor_pose[:2]
        world = (T_world_sensor*scan.T).T
        if max_range is not None:
            d = np.linalg.norm(world - sensor_xy[None, :], axis=1)
            world = world[d <= max_range]
        if world.size == 0:
            return

        self._expand_to_fit(np.vstack([sensor_xy[None, :], world]))
        s_ij = self.world_to_grid(sensor_xy[None, :])[0]
        h, w = self.logodds.shape
        sx, sy = int(s_ij[0]), int(s_ij[1])
        if sx < 0 or sx >= w or sy < 0 or sy >= h:
            return

        ends = self.world_to_grid(world)
        for e in ends:
            ex, ey = int(e[0]), int(e[1])
            if ex < 0 or ex >= w or ey < 0 or ey >= h:
                continue
            cells = list(bresenham(sx, sy, ex, ey))
            if len(cells) <= 1:
                self.logodds[ey, ex] += self.hit_logodds
                continue
            for x, y in cells[:-1]:
                self.logodds[y, x] += self.miss_logodds
            self.logodds[ey, ex] += self.hit_logodds

        np.clip(self.logodds, -self.clip_abs_logodds, self.clip_abs_logodds, out=self.logodds)

    def rebuild_from_history(
        self,
        scans_sensor: list[np.ndarray],
        poses_world_sensor: list[np.ndarray],
        scan_stride: int = 2,
        point_stride: int = 2,
        max_range: float | None = None,
        init_size_m: float = 40.0,
    ) -> None:
        self.reset(init_size_m=init_size_m)
        stride = max(int(scan_stride), 1)
        n = min(len(scans_sensor), len(poses_world_sensor))
        for idx in range(0, n, stride):
            self.update_scan(
                scans_sensor[idx],
                poses_world_sensor[idx],
                point_stride=point_stride,
                max_range=max_range,
            )

    def probability(self) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logodds))

    def trinary_image(
        self,
        occupied_thresh: float = 0.65,
        free_thresh: float = 0.35,
        flip_y: bool = True,
    ) -> np.ndarray:
        p = self.probability()
        occ = p >= occupied_thresh
        free = p <= free_thresh
        img = np.full(p.shape, 205, dtype=np.uint8)
        img[free] = 254
        img[occ] = 0
        return np.flipud(img) if flip_y else img

    def binary_known(
        self,
        occupied_thresh: float = 0.65,
        free_thresh: float = 0.35,
    ) -> Tuple[np.ndarray, np.ndarray]:
        p = self.probability()
        occ = p >= occupied_thresh
        free = p <= free_thresh
        known = occ | free
        binary = np.zeros_like(p, dtype=np.uint8)
        binary[occ] = 1
        return binary, known

    def save_npz(self, path: str | Path, occupied_thresh: float = 0.65, free_thresh: float = 0.35) -> Path:
        binary, known = self.binary_known(occupied_thresh, free_thresh)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            binary_grid=binary.astype(np.uint8),
            known_mask=known.astype(np.uint8),
            probs=self.probability().astype(np.float32),
            origin_xy=self.origin_xy.astype(np.float32),
            resolution=np.float32(self.resolution),
        )
        return p

    def save_ros_map(
        self,
        prefix: str | Path,
        occupied_thresh: float = 0.65,
        free_thresh: float = 0.35,
    ) -> Tuple[Path, Path]:
        probs = self.probability()
        binary, known = self.binary_known(occupied_thresh, free_thresh)
        _ = binary

        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        pgm_path = prefix.with_suffix(".pgm")
        yaml_path = prefix.with_suffix(".yaml")

        occ = probs >= occupied_thresh
        free = probs <= free_thresh
        img = np.full(probs.shape, 205, dtype=np.uint8)
        img[free] = 254
        img[occ] = 0
        img[~known] = 205

        img_to_write = np.flipud(img)
        h, w = img_to_write.shape
        with pgm_path.open("wb") as f:
            f.write(f"P5\n{w} {h}\n255\n".encode("ascii"))
            f.write(img_to_write.tobytes())

        yaml_text = (
            f"image: {pgm_path.name}\n"
            f"resolution: {self.resolution:.6f}\n"
            f"origin: [{float(self.origin_xy[0]):.6f}, {float(self.origin_xy[1]):.6f}, 0.0]\n"
            "negate: 0\n"
            f"occupied_thresh: {float(occupied_thresh):.6f}\n"
            f"free_thresh: {float(free_thresh):.6f}\n"
            "mode: trinary\n"
        )
        yaml_path.write_text(yaml_text, encoding="utf-8")
        return pgm_path, yaml_path
