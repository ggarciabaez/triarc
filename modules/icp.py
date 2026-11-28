"""
PLICP (Point-to-Line ICP) - Scan Matching Algorithm

Implementation of the PLICP algorithm from Censi (2007):
"An ICP variant using a point-to-line metric"

Uses Censi's closed-form solution for the point-to-line metric with
exact Lagrange multiplier optimization (Appendix I).
"""

import numpy as np
from numba import njit, prange, types
from numpy.linalg import det, inv, solve
from scipy.spatial import cKDTree as KDTree

# ============================================================================
# SE(2) Transformation Utilities
# ============================================================================


def angle2rot(theta):
    """Convert angle to 2x2 rotation matrix."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float32)


def transform_points(points, tx, ty, theta):
    """
    Transform 2D points by rotation and translation.

    Args:
        points: (N, 2) array of points
        tx, ty: translation components
        theta: rotation angle in radians

    Returns:
        (N, 2) transformed points
    """
    points = np.asarray(points, dtype=np.float32)
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    x = points[:, 0]
    y = points[:, 1]
    out = np.empty_like(points)
    out[:, 0] = cos_theta * x - sin_theta * y + tx
    out[:, 1] = sin_theta * x + cos_theta * y + ty
    return out


# ============================================================================
# Geometry Utilities
# ============================================================================


def project_to_line(p, q, n):
    """
    Project point p onto infinite line through q with normal n.
    Same as projecting to a segment without clipping the interpolation (better!)
    Args:
        p: (2,) point
        q: (2,) point on line
        n: (2,) unit normal to line

    Returns:
        (2,) projection of p onto line
    """
    return p - n * np.dot(n, p - q)


# ============================================================================
# Normal Estimation
# ============================================================================


def estimate_normals_pca(points, k=10):  # TODO: SPEED THIS UPPPPPP
    """
    Estimate surface normals using PCA over k-nearest neighbors.

    Args:
        points: (N, 2) point cloud
        k: number of neighbors for PCA

    Returns:
        normals: (N, 2) unit normal vectors
    """
    n_pts = points.shape[0]
    if n_pts == 0:
        return np.zeros((0, 2), dtype=np.float32)

    k = int(min(max(k, 2), n_pts))
    tree = KDTree(points)
    _, neighbor_indices = tree.query(points, k=k, workers=-1)
    if neighbor_indices.ndim == 1:
        neighbor_indices = neighbor_indices[:, None]

    neigh = points[neighbor_indices]
    centered = neigh - np.mean(neigh, axis=1, keepdims=True)
    denom = float(max(centered.shape[1] - 1, 1))

    cov_xx = np.sum(centered[:, :, 0] * centered[:, :, 0], axis=1) / denom
    cov_xy = np.sum(centered[:, :, 0] * centered[:, :, 1], axis=1) / denom
    cov_yy = np.sum(centered[:, :, 1] * centered[:, :, 1], axis=1) / denom

    tr = cov_xx + cov_yy
    disc = np.sqrt(np.maximum((cov_xx - cov_yy) ** 2 + 4.0 * cov_xy**2, 0.0))
    lambda_min = 0.5 * (tr - disc)

    # Eigenvector associated with the smallest eigenvalue.
    nx = cov_xy
    ny = lambda_min - cov_xx
    norm = np.sqrt(nx * nx + ny * ny)
    stable = norm > 1e-12

    normals = np.zeros((n_pts, 2), dtype=np.float32)
    normals[stable, 0] = nx[stable] / norm[stable]
    normals[stable, 1] = ny[stable] / norm[stable]
    normals[~stable, 0] = 1.0
    return normals, tree


# ============================================================================
# Correspondence Search
# ============================================================================


def find_point_correspondences(src, tgt_points, tgt_normals, tgt_tree):
    """
    Find closest point correspondence with optional linearity filtering.

    Args:
        src: (N, 2) source points
        tgt_points: (M, 2) target points
        tgt_normals: (M, 2) target point normals
        tgt_tree: KDTree of tgt

    Returns:
        src_kept: source points (potentially filtered)
        q: matched target points
        normals: normals at matched points
    """
    _, indices = tgt_tree.query(src, workers=-1)

    q = tgt_points[indices]
    normals = tgt_normals[indices]

    return src, q, normals


# ============================================================================
# Correspondence Trimming / Outlier Rejection
# ============================================================================


def compute_residuals(p, q1s, normals):
    """
    Compute point-to-line distance residuals.

    Args:
        p: (N, 2) points
        q1s: (N, 2) segment start points
        q2s: (N, 2) segment end points
        normals: (N, 2) unit normals

    Returns:
        (N,) absolute distances from p to lines
    """
    return np.abs(np.sum((p - q1s) * normals, axis=1))


def trim_correspondences(p, q1s, normals, max_dist=0.5, mad_sigma=3.0):
    """
    Remove outlier correspondences using distance and MAD filtering.

    MAD = Median Absolute Deviation. A robust alternative to std dev.

    Args:
        p, q1s, q2s, normals: correspondence data
        max_dist: hard distance threshold
        use_mad: if True, also apply MAD-based filtering
        mad_sigma: number of MAD standard deviations for MAD filter

    Returns:
        p, q1s, q2s, normals: filtered correspondences
    """
    residuals = compute_residuals(p, q1s, normals)
    mask = residuals < max_dist

    if residuals.size > 0:
        median = np.median(residuals)
        mad = np.median(np.abs(residuals - median))
        if mad > 1e-10:
            mask &= np.abs(residuals - median) <= mad_sigma * mad

    return p[mask], q1s[mask], normals[mask]


# ============================================================================
# Robust Loss Weights
# ============================================================================


@njit(
    types.float64[:](types.float32[:], types.unicode_type, types.float64),
    fastmath=True,
    cache=True,
)
def apply_loss_weights(residuals, loss_type="huber", c=0.1):
    """
    Compute correspondence weights based on residuals and loss function.
    KNOWN GOOD WEIGHTS:
    Huber>=0.2 (really soft, degrades below .2 but still works)
    Cauchy>=0.185 (Best!),
    Tukey>=0.185,
    Fair>=0.085 (Second best)
    Args:
        residuals: (N,) point-to-line distances
        loss_type: "huber", "cauchy", "tukey", "fair", or "none"
        c: scale parameter for loss function

    Returns:
        (N,) weights in [0, 1]
    """
    weights = np.ones_like(residuals, dtype=np.float64)
    if loss_type == "huber":
        """
        Huber loss: smooth for small errors, linear for large.
        """
        outliers = residuals > c
        weights[outliers] = c / residuals[outliers]
    elif loss_type == "cauchy":
        """Cauchy loss: more aggressive than Huber at rejecting outliers."""
        weights = 1.0 / (1.0 + (residuals / c) ** 2)
    elif loss_type == "tukey":
        """Tukey biweight: completely rejects outliers beyond threshold."""
        weights -= 1.0
        inliers = residuals <= c
        r = residuals[inliers]
        weights[inliers] = (1 - (r / c) ** 2) ** 2
    elif loss_type == "fair":
        """Fair loss: smooth Cauchy alternative."""
        weights = 1.0 / (1.0 + np.abs(residuals) / c)

    return weights.astype(np.float64)


# ============================================================================
# PLICP Solver (Censi's Closed-Form Solution)
# ============================================================================


def solve_plicp(p, q1s, normals, loss_type="huber", loss_param=0.1):
    """
    Solve for incremental SE(2) transformation using Censi's method.

    Minimizes: sum_i w_i * (n_i^T * (R(theta)*p_i + t - proj_i))^2

    Subject to: cos^2(theta) + sin^2(theta) = 1

    Uses Lagrange multipliers with a quartic polynomial solution.
    See Censi (2007) Appendix I.

    Args:
        p: (N, 2) source points
        q1s: (N, 2) target segment startpoint
        normals: (N, 2) unit normals
        loss_type: robust loss function type
        loss_param: loss function parameter

    Returns:
        x: [tx, ty, cos(theta), sin(theta)] SE(2) transformation
    """
    if len(p) == 0:
        return np.zeros(4, dtype=np.float32)

    # Project points to target lines (vectorized).
    residuals = np.sum(normals * (p - q1s), axis=1, keepdims=True)
    q_proj = p - normals * residuals

    # Compute residuals and weights
    weights = apply_loss_weights(residuals.flatten(), loss_type, loss_param).astype(
        np.float32
    )
    px = p[:, 0]
    py = p[:, 1]

    n = p.shape[0]
    M_i = np.empty((n, 2, 4), dtype=np.float32)
    M_i[:, 0, 0] = 1.0
    M_i[:, 0, 1] = 0.0
    M_i[:, 0, 2] = px
    M_i[:, 0, 3] = -py
    M_i[:, 1, 0] = 0.0
    M_i[:, 1, 1] = 1.0
    M_i[:, 1, 2] = py
    M_i[:, 1, 3] = px

    C = weights[:, None, None] * (normals[:, :, None] * normals[:, None, :])

    M = 2.0 * np.einsum("nia,nij,njb->ab", M_i, C, M_i, optimize=True, dtype=np.float32)
    # print(M_i.shape, C.shape, q_proj.shape)
    g = -2.0 * np.einsum(
        "nab,nbc,nc->a",
        M_i.transpose(0, 2, 1),
        C,
        q_proj,
        optimize=True,
        dtype=np.float32,
    ).reshape(4, 1)

    # Partition M into blocks (Censi Eq. 26)
    A = M[:2, :2]
    B = M[:2, 2:]
    D = M[2:, 2:]

    try:
        A_inv = inv(A)
    except np.linalg.LinAlgError:
        return np.zeros(13, dtype=np.float32)

    S = D - B.T @ A_inv @ B
    S_det = det(S)
    S_trace = np.trace(S)
    S_A = S_det * inv(S)  # Adjugate of S

    # Build quartic polynomial coefficients
    K2 = np.block(
        [[A_inv @ B @ B.T @ A_inv.T, -A_inv @ B], [-(A_inv @ B).T, np.eye(2)]]
    )

    K1 = np.block(
        [
            [A_inv @ B @ S_A @ B.T @ A_inv.T, -A_inv @ B @ S_A],
            [-(A_inv @ B @ S_A).T, S_A],
        ]
    )

    K0 = np.block(
        [
            [A_inv @ B @ S_A.T @ S_A @ B.T @ A_inv.T, -A_inv @ B @ S_A.T @ S_A],
            [-(A_inv @ B @ S_A.T @ S_A).T, S_A.T @ S_A],
        ]
    )

    c2_lhs = 4.0 * (g.T @ K2 @ g).item()
    c1_lhs = 4.0 * (g.T @ K1 @ g).item()
    c0_lhs = (g.T @ K0 @ g).item()

    # Quartic polynomial: p4*λ^4 + p3*λ^3 + p2*λ^2 + p1*λ + p0 = 0
    p4 = -16.0
    p3 = -16.0 * S_trace
    p2 = c2_lhs - (4.0 * S_trace**2 + 8.0 * S_det)
    p1 = c1_lhs - (4.0 * S_trace * S_det)
    p0 = c0_lhs - S_det**2

    roots = np.roots([p4, p3, p2, p1, p0])
    real_roots = roots[np.isreal(roots)].real

    if len(real_roots) == 0:
        return np.zeros(13, dtype=np.float32)

    lambda_opt = np.max(real_roots)

    # Solve for x (Censi Eq. 24)
    W = np.diag([0.0, 0.0, 1.0, 1.0])
    H = M + 2.0 * lambda_opt * W

    try:
        x = solve(-H, g).ravel()
    except np.linalg.LinAlgError:
        return np.zeros(13, dtype=np.float32)
    return np.array(
        [
            x[0],
            x[1],
            x[2],
            x[3],
            A[0, 0],
            A[0, 1],
            B[0, 1],
            A[1, 0],
            A[1, 1],
            B[1, 1],
            B[0, 1],
            B[1, 1],
            D[1, 1],
        ],
        dtype=np.float32,
    )


@njit(
    types.float32[:](
        types.float32[:, :],
        types.float32[:, :],
        types.float32[:, :],
        types.unicode_type,
        types.float64,
    ),
    fastmath=True,  # for the love of god keep this on. it WILL explode if it isn't on.
    cache=True,
)
def fast_solve_plicp(p, q1s, normals, loss_type="huber", loss_param=0.1):
    n_pts = p.shape[0]
    if n_pts == 0:
        return np.zeros(13, dtype=np.float32)

    # 1. Weights and Residuals
    # (Assuming these are optimized/vectorized elsewhere)
    residuals = np.sum(normals * (p - q1s), axis=1)
    # weights shape: (N,)
    weights = apply_loss_weights(residuals, loss_type, loss_param)
    # mse = np.sum(weights*residuals**2)/(n_pts-3)
    # 2. Build M components (A, B, D) and g
    # M = 2 * sum( M_i^T * n_i * n_i^T * M_i )
    # Let C_i = 2 * weights_i * (n_i * n_i^T)
    nx = normals[:, 0]
    ny = normals[:, 1]
    px = p[:, 0]
    py = p[:, 1]

    # Pre-calculate weighted normal components
    w2 = 2.0 * weights
    w_nxnx = w2 * nx * nx
    w_nxny = w2 * nx * ny
    w_nyny = w2 * ny * ny

    # A (2x2) - Translation part
    A = np.array(
        [[np.sum(w_nxnx), np.sum(w_nxny)], [np.sum(w_nxny), np.sum(w_nyny)]],
        dtype=np.float32,
    )

    # B (2x2) - Cross part
    # From M_i structure: B_i = C_i * [px, -py; py, px]
    b00 = np.sum(w_nxnx * px + w_nxny * py)
    b01 = np.sum(w_nxnx * -py + w_nxny * px)
    b10 = np.sum(w_nxny * px + w_nyny * py)
    b11 = np.sum(w_nxny * -py + w_nyny * px)
    B = np.array([[b00, b01], [b10, b11]], dtype=np.float32)

    # D (2x2) - Rotation part
    # D_i = [px, py; -py, px] * C_i * [px, -py; py, px]
    # For SE(2) PL-ICP, D often simplifies, but let's be explicit:
    d00 = np.sum(w_nxnx * px**2 + 2 * w_nxny * px * py + w_nyny * py**2)
    d01 = np.sum(w_nxnx * -px * py + w_nxny * (px**2 - py**2) + w_nyny * px * py)
    d11 = np.sum(w_nxnx * py**2 - 2 * w_nxny * px * py + w_nyny * px**2)
    D = np.array([[d00, d01], [d01, d11]], dtype=np.float32)

    # g (4x1)
    # We need q_proj (the projection of source onto target line)
    # q_proj = p - n * (n^T * (p - q1))
    # g_i = -2 * weights_i * M_i^T * n_i * n_i^T * q_proj_i
    dot_pq = np.sum(normals * (p - q1s), axis=1)
    q_proj_x = p[:, 0] - nx * dot_pq
    q_proj_y = p[:, 1] - ny * dot_pq

    # Linear part of the error
    # g1: first two components, g2: last two
    term_x = w_nxnx * q_proj_x + w_nxny * q_proj_y
    term_y = w_nxny * q_proj_x + w_nyny * q_proj_y

    g1 = -np.array([np.sum(term_x), np.sum(term_y)], dtype=np.float32)
    g2 = -np.array(
        [np.sum(term_x * px + term_y * py), np.sum(term_x * -py + term_y * px)],
        dtype=np.float32,
    )

    # 3. Solve 2x2 Inversions and Schur Complement
    det_A = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    if abs(det_A) < 1e-12:
        return np.zeros(13, dtype=np.float32)
    A_inv = np.array([[A[1, 1], -A[0, 1]], [-A[1, 0], A[0, 0]]]) / det_A

    # Intermediate matrices for the quartic
    Y = A_inv @ B
    S = D - B.T @ Y
    det_S = S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0]
    S_trace = S[0, 0] + S[1, 1]
    S_adj = np.array([[S[1, 1], -S[0, 1]], [-S[1, 0], S[0, 0]]])

    # v vector: the rotation-only part of the gradient
    v = g2 - Y.T @ g1

    # 4. Quartic Coefficients
    # These match the expanded g.T @ K @ g logic exactly
    c2_lhs = 4.0 * np.dot(v, v)
    c1_lhs = 4.0 * np.dot(v, S_adj @ v)
    c0_lhs = np.dot(v, (S_adj.T @ S_adj) @ v)

    p4, p3 = -16.0, -16.0 * S_trace
    p2 = c2_lhs - (4.0 * S_trace**2 + 8.0 * det_S)
    p1 = c1_lhs - (4.0 * S_trace * det_S)
    p0 = c0_lhs - det_S**2

    roots = np.roots(np.array([p4, p3, p2, p1, p0], dtype=np.complex128))
    real_roots = roots[np.isreal(roots)].real
    lambda_opt = np.max(real_roots) if len(real_roots) > 0 else 0.0

    # 5. Final Solution using lambda_opt
    # Solve (S + 2*lambda*I) * x_rot = -v
    S_hat = S + 2.0 * lambda_opt * np.eye(2)
    det_shat = S_hat[0, 0] * S_hat[1, 1] - S_hat[0, 1] * S_hat[1, 0]
    S_hat_inv = (
        np.array([[S_hat[1, 1], -S_hat[0, 1]], [-S_hat[1, 0], S_hat[0, 0]]]) / det_shat
    )

    x_rot = S_hat_inv.astype(np.float32) @ (-v)
    x_trans = A_inv @ (-g1 - B @ x_rot)

    # 3. Invert and Scale
    return np.array(
        [
            x_trans[0],
            x_trans[1],
            x_rot[0],
            x_rot[1],
            A[0, 0],
            A[0, 1],
            B[0, 1],
            A[1, 0],
            A[1, 1],
            B[1, 1],
            B[0, 1],
            B[1, 1],
            D[1, 1],
        ],
        dtype=np.float32,
    )


# ============================================================================
# Main ICP Algorithm
# ============================================================================


def ICP(
    src,
    tgt,
    max_iter=50,
    loss="cauchy",
    loss_param=0.185,
    max_dist=1.0,
    mad_sigma=3.0,
    normal_neighbors=3,
    use_fast_solver=True,
    verbose=False,
):
    """
    PLICP: Iterative Closest Point with point-to-line metric.

    Aligns source point cloud to target using Censi's PLICP algorithm.

    Args:
        src: (N, 2) source point cloud
        tgt: (M, 2) target point cloud
        max_iter: maximum number of iterations
        loss: robust loss function ("huber", "cauchy", "tukey", "fair", "none")
        loss_param: loss function parameter (threshold or scale)
        max_dist: hard distance threshold for correspondences (meters)
        mad_sigma: MAD threshold multiplier for outlier rejection
        normal_neighbors: k for PCA-based normal estimation
        verbose: print iteration info

    Returns:
        T: (3, 3) homogeneous transformation matrix
    """
    src = np.asarray(src, dtype=np.float32)
    tgt = np.asarray(tgt, dtype=np.float32)

    if src.shape[0] == 0 or tgt.shape[0] == 0:
        raise ValueError("Empty point clouds")

    # Prepare target representation
    tgt_normals, tgt_tree = estimate_normals_pca(tgt, k=normal_neighbors)

    # Initialize transformation
    T_global = np.eye(3, dtype=np.float32)

    for iteration in range(max_iter):
        # Transform source to current frame
        src_curr = src @ T_global[:2, :2].T + T_global[:2, 2]

        # Find correspondences
        src_curr, q, normals = find_point_correspondences(
            src_curr, tgt, tgt_normals, tgt_tree
        )

        # Trim outliers
        src_curr, q, normals = trim_correspondences(
            src_curr, q, normals, max_dist, mad_sigma
        )

        if len(src_curr) < 3:
            if verbose:
                print(f"[ICP] Iteration {iteration}: Too few correspondences, stopping")
            break

        # Solve for incremental transform
        if use_fast_solver:
            x_opt = fast_solve_plicp(src_curr, q, normals, loss, loss_param)
        else:
            x_opt = solve_plicp(src_curr, q, normals, loss, loss_param)

        if x_opt[2] == 0.0 and x_opt[3] == 0.0:
            if verbose:
                print(f"[ICP] Iteration {iteration}: Solver failed")
            break

        # Extract and normalize rotation
        dx, dy, c, s = x_opt[:4]
        norm_cs = np.sqrt(c * c + s * s)
        c, s = c / (norm_cs + 1e-10), s / (norm_cs + 1e-10)

        # Build incremental transform
        T_inc = np.array([[c, -s, dx], [s, c, dy], [0, 0, 1]], dtype=np.float32)

        # Compose with global transform
        T_global = T_inc @ T_global

        # Check convergence
        trans_norm = np.linalg.norm(T_inc[:2, 2])
        rot_angle = np.abs(np.arctan2(s, c))
        """
        if verbose:
            print(f"[ICP] Iteration {iteration}: trans={trans_norm:.6f}, "
                  f"rot={np.degrees(rot_angle):.6f}°, corr={len(src_curr)}")
        """
        if trans_norm < 1e-4 and rot_angle < 1e-4:
            # if verbose:
            #     print(f"[ICP] Converged after {iteration + 1} iterations")
            break
    residuals = np.sum(normals * (src_curr - q), axis=1)
    weights = apply_loss_weights(residuals, loss, loss_param)
    mse = np.sum(weights * residuals**2) / (len(src_curr) - 3)
    try:
        cov = mse * np.linalg.inv(x_opt[4:].reshape(3, 3))
    except np.linalg.LinAlgError:
        print(x_opt)
        return T_global, np.eye(3)
    return T_global, cov


# ============================================================================
# Utility: Test Data Generation
# ============================================================================


def generate_test_data(
    n_pts=100, noise_std=0.0, phase_shift=0.0, rotation=0.0, translation=(0, 0)
):
    """
    Generate synthetic sine-wave test data.

    Useful for testing and debugging ICP.

    Args:
        n_pts: number of points
        noise_std: Gaussian noise standard deviation
        phase_shift: phase shift for source
        rotation: rotation of source (radians)
        translation: (tx, ty) translation of source

    Returns:
        src, tgt: two point clouds as (N, 2) arrays
    """
    x = np.linspace(0, 2 * np.pi, n_pts)
    y = np.sin(x)
    tgt = np.stack([x, y], axis=1)

    y_src = np.sin(x + phase_shift)
    if noise_std > 0:
        y_src += np.random.normal(0, noise_std, n_pts)
    src = np.stack([x, y_src], axis=1)
    src = transform_points(src, *translation, rotation)

    return src, tgt


if __name__ == "__main__":
    from time import perf_counter

    # Quick test
    src, tgt = generate_test_data(
        n_pts=100, noise_std=0.2, rotation=np.deg2rad(10), translation=(1, 1)
    )

    # warmup
    T = ICP(src, tgt, verbose=True)

    start = perf_counter()
    for i in range(100):
        T, cov = ICP(src, tgt, verbose=True)
    print(100 / (perf_counter() - start))
    print("\nFinal transformation matrix:")
    print(T)
    print(
        f"\nExtracted pose: x={T[0, 2]:.4f}, y={T[1, 2]:.4f}, "
        f"theta={np.degrees(np.arctan2(T[1, 0], T[0, 0])):.4f}°"
    )
    print(cov)
    # fast_solve_plicp.parallel_diagnostics(level=4)

    from matplotlib import pyplot as plt

    plt.scatter(*src.T, label="src")
    plt.scatter(*tgt.T, label="tgt")
    transformed_points = transform_points(
        src, T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])
    )
    plt.scatter(
        *transformed_points.T, label="transformed_points"
    )  # transforms are weird, man.
    plt.legend()
    plt.show()
