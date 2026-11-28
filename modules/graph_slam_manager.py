"""
GraphSLAMManager
================
Real-time Graph SLAM backed by GTSAM iSAM2.

Designed to sit alongside an SE2ScanMatcher in your robot control loop:

    manager = GraphSLAMManager(scan_matcher=matcher, visualizer=viz)
    ...
    while running:
        sm_delta, cov = matcher.add_scan(scan, ...)
        pose = manager.update(sm_delta, cov, scan)
        viz.log_state(pose, scan, manager.get_map(), ...)

Key responsibilities
--------------------
- Maintain a factor graph of scan-matching deltas (iSAM2 incremental updates).
- Periodically detect loop-closure candidates using pose proximity + ICP.
- On closure: rebuild the VoxelMap from stored scans + optimised poses and
  optionally push a Rerun log update so the live view reflects the correction.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
from spatialmath import SE2

# ── optional deps ────────────────────────────────────────────────────────────
try:
    import gtsam
    from gtsam import (
        ISAM2,
        ISAM2Params,
        NonlinearFactorGraph,
        Values,
        Pose2,
        noiseModel,
        BetweenFactorPose2,
        PriorFactorPose2,
    )
    _GTSAM_OK = True
except ImportError:
    _GTSAM_OK = False

try:
    import rerun as rr
    _RR_OK = True
except ImportError:
    _RR_OK = False

from modules.icp import ICP, transform_points
from modules.utilities import VoxelMap


# ── helpers ───────────────────────────────────────────────────────────────────

def _wrap(theta: float | np.ndarray) -> float | np.ndarray:
    return np.arctan2(np.sin(theta), np.cos(theta))


def _se2_to_np(t: SE2) -> np.ndarray:
    """SE2 → [x, y, theta]."""
    M = t.A          # 3×3 homogeneous
    return np.array([M[0, 2], M[1, 2], np.arctan2(M[1, 0], M[0, 0])], dtype=np.float64)


def _np_to_pose2(p: np.ndarray) -> "Pose2":
    return Pose2(float(p[0]), float(p[1]), float(p[2]))


def _pose2_to_np(p: "Pose2") -> np.ndarray:
    return np.array([p.x(), p.y(), p.theta()], dtype=np.float64)


def _cov3_to_gtsam(cov: np.ndarray) -> "gtsam.noiseModel.Gaussian.Covariance":
    """Convert a 3×3 covariance (x,y,theta) to a GTSAM Gaussian model."""
    c = np.asarray(cov, dtype=np.float64)
    if c.shape == (3, 3):
        return noiseModel.Gaussian.Covariance(c)
    # scalar or 1-D diagonal → diagonal noise
    if c.ndim == 0 or (c.ndim == 1 and c.size == 1):
        sig = float(np.sqrt(c.flat[0]))
        return noiseModel.Diagonal.Sigmas(np.array([sig, sig, sig * 0.1]))
    if c.ndim == 1 and c.size == 3:
        return noiseModel.Diagonal.Sigmas(np.sqrt(np.abs(c)))
    raise ValueError(f"Unexpected covariance shape {c.shape}")


def _pose_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dx, dy = b[0] - a[0], b[1] - a[1]
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([c * dx + s * dy, -s * dx + c * dy, _wrap(b[2] - a[2])], dtype=np.float64)


def _pose_mat(p: np.ndarray) -> np.ndarray:
    c, s = np.cos(p[2]), np.sin(p[2])
    return np.array([[c, -s, p[0]], [s, c, p[1]], [0., 0., 1.]], dtype=np.float64)


def _mat_to_pose(T: np.ndarray) -> np.ndarray:
    return np.array([T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])], dtype=np.float64)


def _nn_rmse(src: np.ndarray, tgt: np.ndarray) -> float:
    if len(src) == 0 or len(tgt) == 0:
        return np.inf
    d, _ = cKDTree(tgt).query(src, k=1)
    return float(np.sqrt(np.mean(d * d)))


# ── main class ────────────────────────────────────────────────────────────────

class GraphSLAMManager:
    """
    Incremental Graph SLAM (iSAM2) manager for real-time robot operation.

    Parameters
    ----------
    scan_matcher : SE2ScanMatcher
        The active scan matcher whose internal VoxelMap will be rebuilt after
        loop closures.
    visualizer : optional
        A RerunLiveVisualizer (or any object with a `log_graphslam` method).
        Called after every loop closure to push corrected trajectories / maps.
    map_voxel_size : float
        Voxel resolution for the corrected map rebuild (metres).
    map_scan_stride : int
        Use every N-th stored scan when rebuilding the map (reduces cost).
    loop_radius : float
        Spatial radius [m] to search for loop-closure candidates.
    loop_min_separation : int
        Minimum number of graph nodes between candidate pair.
    loop_max_per_node : int
        Maximum loop edges added per new node per check.
    loop_max_heading_deg : float
        Maximum heading difference [°] between loop candidate poses.
    loop_check_every : int
        Run loop detection every N nodes (keeps overhead low online).
    icp_max_corr_trans : float
        Maximum ICP correction translation [m] for a loop to be accepted.
    icp_max_corr_rot_deg : float
        Maximum ICP correction rotation [°] for a loop to be accepted.
    icp_post_rmse : float
        Maximum post-ICP nearest-neighbour RMSE [m] for a loop to be accepted.
    prior_sigmas : tuple[float, float, float]
        Prior noise on the first node (x, y, theta).
    odom_sigmas : tuple[float, float, float]
        Fallback odometry noise sigmas used when `cov` is None / scalar.
    loop_sigmas : tuple[float, float, float]
        Noise applied to accepted loop factors.
    loop_robust : str
        Robust loss for loop factors: "none" | "huber" | "cauchy".
    loop_robust_k : float
        Robust loss scale parameter.
    async_loop_closure : bool
        If True, loop-closure ICP runs in a background thread so it never
        blocks the control loop.  The VoxelMap / pose corrections are applied
        at the start of the *next* update() call.
    """

    def __init__(
        self,
        scan_matcher,
        visualizer=None,
        *,
        map_voxel_size: float = 0.08,
        map_scan_stride: int = 3,
        loop_radius: float = 1.5,
        loop_min_separation: int = 60,
        loop_max_per_node: int = 1,
        loop_max_heading_deg: float = 60.0,
        loop_check_every: int = 10,
        icp_max_corr_trans: float = 1.0,
        icp_max_corr_rot_deg: float = 20.0,
        icp_post_rmse: float = 0.25,
        prior_sigmas: Tuple[float, float, float] = (0.01, 0.01, np.deg2rad(0.5)),
        odom_sigmas: Tuple[float, float, float] = (0.10, 0.10, np.deg2rad(2.0)),
        loop_sigmas: Tuple[float, float, float] = (0.05, 0.05, np.deg2rad(1.0)),
        loop_robust: str = "huber",
        loop_robust_k: float = 1.5,
        async_loop_closure: bool = True,
    ) -> None:
        if not _GTSAM_OK:
            raise ImportError("gtsam is required for GraphSLAMManager")

        self.matcher = scan_matcher
        self.viz = visualizer

        # config
        self._map_voxel_size = map_voxel_size
        self._map_scan_stride = map_scan_stride
        self._loop_radius = loop_radius
        self._loop_min_sep = loop_min_separation
        self._loop_max_per = loop_max_per_node
        self._loop_max_hdg = np.deg2rad(loop_max_heading_deg)
        self._loop_check_every = loop_check_every
        self._icp_max_trans = icp_max_corr_trans
        self._icp_max_rot = np.deg2rad(icp_max_corr_rot_deg)
        self._icp_max_rmse = icp_post_rmse
        self._odom_sigmas = np.array(odom_sigmas, dtype=np.float64)
        self._loop_robust = loop_robust
        self._loop_robust_k = loop_robust_k
        self._async = async_loop_closure

        # noise models
        self._prior_noise = noiseModel.Diagonal.Sigmas(np.array(prior_sigmas, dtype=np.float64))
        self._loop_noise = self._make_loop_noise(
            noiseModel.Diagonal.Sigmas(np.array(loop_sigmas, dtype=np.float64))
        )

        # iSAM2
        params = ISAM2Params()
        params.setRelinearizeThreshold(0.01)
        params.relinearizeSkip = 1
        self._isam: ISAM2 = ISAM2(params)
        self._graph = NonlinearFactorGraph()
        self._init_vals = Values()

        # state
        self._node_id: int = -1          # index of the most recent node
        self._poses: List[np.ndarray] = []    # optimised pose for each node [x,y,th]
        self._scans: List[np.ndarray] = []    # local-frame scans for ICP
        self._added_loop_keys: set = set()

        # async closure bookkeeping
        self._closure_lock = threading.Lock()
        self._pending_loop_edges: List[Tuple[int, int, np.ndarray]] = []
        self._closure_thread: Optional[threading.Thread] = None

    # ── public API ────────────────────────────────────────────────────────────

    def update(
        self,
        delta: SE2,
        cov: np.ndarray,
        scan_local: Optional[np.ndarray] = None,
    ) -> SE2:
        """
        Add a new node to the graph and return the latest optimised SE2 pose.

        Parameters
        ----------
        delta : SE2
            Relative pose change from the scan matcher (world frame increment).
        cov : np.ndarray
            3×3 (or scalar) covariance from the scan matcher.
        scan_local : np.ndarray, optional
            Nx2 point cloud in the robot's local frame, used for loop ICP.
            If omitted, loop closures will not be attempted.

        Returns
        -------
        SE2
            Latest globally-optimised robot pose.
        """
        # ── apply any finished async loop closures ────────────────────────
        self._flush_pending_loops()

        # ── create new node ───────────────────────────────────────────────
        self._node_id += 1
        nid = self._node_id
        key = gtsam.symbol('x', nid)

        delta_np = _se2_to_np(delta)

        if nid == 0:
            # First node: prior factor + initial value at origin
            p0 = Pose2(0.0, 0.0, 0.0)
            self._graph.add(PriorFactorPose2(key, p0, self._prior_noise))
            self._init_vals.insert(key, p0)
            self._poses.append(np.array([0.0, 0.0, 0.0]))
        else:
            prev_pose = self._poses[nid - 1]
            # Compose odometry delta onto previous pose to get initial guess
            pred_np = self._compose(prev_pose, delta_np)
            self._init_vals.insert(key, _np_to_pose2(pred_np))

            # Between factor: scan-match delta
            noise = self._make_odom_noise(cov)
            self._graph.add(
                BetweenFactorPose2(
                    gtsam.symbol('x', nid - 1),
                    key,
                    _np_to_pose2(delta_np),
                    noise,
                )
            )
            self._poses.append(pred_np)

        # ── incremental update ────────────────────────────────────────────
        self._isam.update(self._graph, self._init_vals)
        self._graph.resize(0)
        self._init_vals.clear()

        # Pull fresh estimate for the latest node
        result = self._isam.calculateEstimate()
        self._poses[nid] = _pose2_to_np(result.atPose2(gtsam.symbol('x', nid)))

        # Store scan for future loop ICP
        if scan_local is not None:
            self._scans.append(scan_local.astype(np.float32))
        else:
            self._scans.append(np.empty((0, 2), dtype=np.float32))

        # ── loop closure check ────────────────────────────────────────────
        if (
            scan_local is not None
            and nid >= self._loop_min_sep
            and nid % self._loop_check_every == 0
            and (self._closure_thread is None or not self._closure_thread.is_alive())
        ):
            candidates = self._find_loop_candidates(nid)
            if candidates:
                if self._async:
                    self._closure_thread = threading.Thread(
                        target=self._run_icp_and_queue,
                        args=(candidates,),
                        daemon=True,
                    )
                    self._closure_thread.start()
                else:
                    verified = self._verify_candidates_icp(candidates)
                    if verified:
                        self._apply_loop_edges(verified)

        return self.get_pose_se2()

    def get_pose_se2(self) -> SE2:
        """Return the latest optimised pose as an SE2 object."""
        if not self._poses:
            return SE2()
        p = self._poses[self._node_id]
        return SE2(p[0], p[1], p[2])

    def get_optimised_poses(self) -> np.ndarray:
        """Return all optimised poses as an (N, 3) array [x, y, theta]."""
        if not self._poses:
            return np.empty((0, 3))
        return np.array(self._poses, dtype=np.float64)

    def rebuild_map(self) -> np.ndarray:
        """
        Rebuild and return a voxel-filtered 2-D point cloud from stored scans
        using the current optimised poses.  Also replaces the scan matcher's
        internal VoxelMap so it tracks corrected geometry going forward.
        """
        vmap = VoxelMap(self._map_voxel_size)
        poses = self.get_optimised_poses()
        for idx, scan in enumerate(self._scans):
            if idx % max(self._map_scan_stride, 1) != 0:
                continue
            if len(scan) == 0:
                continue
            p = poses[idx].astype(np.float32)
            world_pts = transform_points(scan, p[0], p[1], p[2])
            vmap.add_points(world_pts)

        new_map = vmap.get_points()

        self._sync_scan_matcher(new_map)

        return new_map

    # ── internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _compose(a: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """Compose SE2 a ⊕ delta (both as [x, y, θ])."""
        c, s = np.cos(a[2]), np.sin(a[2])
        nx = a[0] + c * delta[0] - s * delta[1]
        ny = a[1] + s * delta[0] + c * delta[1]
        nt = _wrap(a[2] + delta[2])
        return np.array([nx, ny, nt], dtype=np.float64)

    def _make_odom_noise(self, cov: np.ndarray):
        try:
            return _cov3_to_gtsam(cov)
        except Exception:
            return noiseModel.Diagonal.Sigmas(self._odom_sigmas)

    def _make_loop_noise(self, base_model):
        if self._loop_robust == "huber":
            return noiseModel.Robust.Create(
                noiseModel.mEstimator.Huber.Create(self._loop_robust_k),
                base_model,
            )
        if self._loop_robust == "cauchy":
            return noiseModel.Robust.Create(
                noiseModel.mEstimator.Cauchy.Create(self._loop_robust_k),
                base_model,
            )
        return base_model

    def _sync_scan_matcher(self, new_map: np.ndarray) -> None:
        """Push corrected map/pose/last-scan back into the scan matcher."""
        # Update map
        if hasattr(self.matcher, "replace_map"):
            self.matcher.replace_map(new_map)
        else:
            # Fallback: directly swap out the underlying VoxelMap if exposed.
            for attr in ("global_map", "_voxel_map", "voxel_map", "_map", "map"):
                if not hasattr(self.matcher, attr):
                    continue
                vm = getattr(self.matcher, attr)
                if hasattr(vm, "clear") and hasattr(vm, "add_points"):
                    vm.clear()
                    vm.add_points(new_map)
                break

        # Update current matcher pose to the latest optimized graph pose.
        p = self._poses[self._node_id] if self._poses else np.array([0.0, 0.0, 0.0], dtype=np.float64)
        if hasattr(self.matcher, "set_pose"):
            self.matcher.set_pose(p.copy())
        elif hasattr(self.matcher, "pose"):
            self.matcher.pose = SE2(float(p[0]), float(p[1]), float(p[2]))

        # Keep prev_scan consistent with corrected pose for scan-to-scan mode.
        if self._scans and hasattr(self.matcher, "prev_scan"):
            last_scan = self._scans[self._node_id] if self._node_id < len(self._scans) else np.empty((0, 2))
            if len(last_scan) > 0:
                self.matcher.prev_scan = transform_points(last_scan, p[0], p[1], p[2]).astype(np.float32)

    def _find_loop_candidates(
        self, current_id: int
    ) -> List[Tuple[int, int, np.ndarray]]:
        poses = np.array(self._poses, dtype=np.float64)
        ref_count = current_id - self._loop_min_sep
        if ref_count <= 0:
            return []

        tree = cKDTree(poses[:ref_count, :2])
        cands_idx = tree.query_ball_point(poses[current_id, :2], r=self._loop_radius)

        scored = []
        for j in cands_idx:
            if current_id - j < self._loop_min_sep:
                continue
            dth = abs(_wrap(poses[current_id, 2] - poses[j, 2]))
            if dth > self._loop_max_hdg:
                continue
            dxy = float(np.linalg.norm(poses[current_id, :2] - poses[j, :2]))
            scored.append((dxy, j))

        scored.sort(key=lambda x: x[0])
        out = []
        used = set()
        for _, j in scored:
            key = (j, current_id)
            if key in used or key in self._added_loop_keys:
                continue
            used.add(key)
            out.append((j, current_id, _pose_between(poses[j], poses[current_id])))
            if len(out) >= self._loop_max_per:
                break
        return out

    def _verify_candidates_icp(
        self, candidates: List[Tuple[int, int, np.ndarray]]
    ) -> List[Tuple[int, int, np.ndarray]]:
        verified = []
        icp_kw = dict(
            max_iter=30,
            loss="fair",
            loss_param=0.2,
            max_dist=0.85,
            normal_neighbors=3,
            mad_sigma=3.0,
            use_fast_solver=True,
            verbose=False,
        )
        for j, i, rel_pred in candidates:
            src = self._scans[i]
            tgt = self._scans[j]
            if len(src) < 20 or len(tgt) < 20:
                continue

            src_warped = transform_points(src, rel_pred[0], rel_pred[1], rel_pred[2])
            T_corr, _ = ICP(src_warped, tgt, **icp_kw)
            corr = _mat_to_pose(T_corr.astype(np.float64))

            if np.linalg.norm(corr[:2]) > self._icp_max_trans:
                continue
            if abs(_wrap(corr[2])) > self._icp_max_rot:
                continue

            rel_meas = _mat_to_pose(T_corr.astype(np.float64) @ _pose_mat(rel_pred))
            src_check = transform_points(src, rel_meas[0], rel_meas[1], rel_meas[2])
            if _nn_rmse(src_check, tgt) > self._icp_max_rmse:
                continue

            verified.append((j, i, rel_meas))
        return verified

    def _run_icp_and_queue(self, candidates: List[Tuple[int, int, np.ndarray]]) -> None:
        """Background thread: verify candidates and queue results."""
        verified = self._verify_candidates_icp(candidates)
        if verified:
            with self._closure_lock:
                self._pending_loop_edges.extend(verified)

    def _flush_pending_loops(self) -> None:
        """Apply any verified loop edges that arrived from the background thread."""
        with self._closure_lock:
            if not self._pending_loop_edges:
                return
            edges = list(self._pending_loop_edges)
            self._pending_loop_edges.clear()
        self._apply_loop_edges(edges)

    def _apply_loop_edges(self, edges: List[Tuple[int, int, np.ndarray]]) -> None:
        """Insert loop factors, re-run iSAM2, rebuild map, and notify visualizer."""
        new_graph = NonlinearFactorGraph()
        new_vals = Values()

        for j, i, rel_meas in edges:
            key_pair = (j, i)
            if key_pair in self._added_loop_keys:
                continue
            self._added_loop_keys.add(key_pair)
            new_graph.add(
                BetweenFactorPose2(
                    gtsam.symbol('x', j),
                    gtsam.symbol('x', i),
                    _np_to_pose2(rel_meas),
                    self._loop_noise,
                )
            )

        if new_graph.size() == 0:
            return

        self._isam.update(new_graph, new_vals)
        # Extra passes help non-linear loops converge cleanly
        for _ in range(4):
            self._isam.update()

        # Refresh all stored poses from the updated estimate
        result = self._isam.calculateEstimate()
        for k in range(self._node_id + 1):
            sym = gtsam.symbol('x', k)
            if result.exists(sym):
                self._poses[k] = _pose2_to_np(result.atPose2(sym))

        print(
            f"[GraphSLAM] Loop closure applied: {len(edges)} edge(s), "
            f"total loops={len(self._added_loop_keys)}"
        )

        # Rebuild the scan matcher's map with corrected geometry
        corrected_map = self.rebuild_map()

        # Notify the visualizer (live Rerun update)
        self._log_correction(corrected_map)

    def _log_correction(self, corrected_map: np.ndarray) -> None:
        """Push corrected trajectory + map to Rerun if available."""
        # Via the live visualizer wrapper (if it exposes a method)
        if self.viz is not None and hasattr(self.viz, "log_graphslam"):
            traj = self.get_optimised_poses()
            self.viz.log_graphslam(traj, corrected_map)
            return

        # Direct Rerun logging as fallback
        if not _RR_OK:
            return
        traj = self.get_optimised_poses()
        if len(traj) > 1:
            rr.log(
                "graphslam/optimized_trajectory",
                rr.LineStrips3D(
                    [np.hstack([traj[:, :2], np.zeros((len(traj), 1))])],
                    colors=[0, 255, 200],
                ),
            )
        if len(corrected_map) > 0:
            rr.log(
                "graphslam/optimized_map",
                rr.Points3D(
                    np.hstack([corrected_map, np.zeros((len(corrected_map), 1))]),
                    colors=[100, 255, 255],
                    radii=0.02,
                ),
            )
