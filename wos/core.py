"""
wos/core.py — Shared Walk on Spheres (WoS) core module (2D, vectorized CPU/NumPy)
MVA GDA Project — Sawhney & Crane (2020) / Sawhney et al. (2022)
"""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple
import numpy as np

Array = np.ndarray
ScalarField = Callable[[Array], Array]
VectorField = Callable[[Array], Array]


# =============================================================================
# 1. UNIFIED PROBLEM INTERFACE (SHARED BY STUDENTS A, B, AND C)
# =============================================================================

@dataclass
class Problem:
    """
    Unified definition of a 2D elliptic PDE with Dirichlet boundary conditions:
        -div(alpha(x) * grad u(x)) + sigma(x) * u(x) = f(x)   on Omega
        u(x) = g(x)                                            on dOmega

    SDF sign convention:
        sdf(x) < 0  inside the domain Omega
        sdf(x) == 0 on the boundary dOmega
        sdf(x) > 0  outside the domain
    All callables accept an array x of shape (M, 2).
    """
    sdf: ScalarField
    g: ScalarField
    f: Optional[ScalarField] = None
    alpha: Optional[ScalarField] = None
    grad_alpha: Optional[VectorField] = None
    lap_alpha: Optional[ScalarField] = None
    sigma: Optional[ScalarField] = None
    exact: Optional[ScalarField] = None


# =============================================================================
# 2. 2D SDF PRIMITIVES & CSG OPERATIONS
# =============================================================================

def sdf_disk(x: Array, center: Tuple[float, float] = (0.0, 0.0), radius: float = 0.5) -> Array:
    """Signed distance to a 2D disk."""
    c = np.asarray(center, dtype=np.float64)
    return np.linalg.norm(x - c, axis=-1) - radius


def sdf_box(x: Array, center: Tuple[float, float] = (0.5, 0.5), half_size: Tuple[float, float] = (0.5, 0.5)) -> Array:
    """Signed distance to an axis-aligned 2D box."""
    c = np.asarray(center, dtype=np.float64)
    b = np.asarray(half_size, dtype=np.float64)
    q = np.abs(x - c) - b
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(np.maximum(q[..., 0], q[..., 1]), 0.0)


def sdf_segment(x: Array, a: Tuple[float, float], b: Tuple[float, float], thickness: float = 0.0) -> Array:
    """Signed distance to a 2D line segment (capsule with given thickness)."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    pa = x - a_arr
    ba = b_arr - a_arr
    h = np.clip(np.sum(pa * ba, axis=-1) / np.dot(ba, ba), 0.0, 1.0)
    return np.linalg.norm(pa - h[..., None] * ba, axis=-1) - thickness


def csg_union(d1: Array, d2: Array) -> Array:
    """Boolean union of two SDFs."""
    return np.minimum(d1, d2)


def csg_intersection(d1: Array, d2: Array) -> Array:
    """Boolean intersection of two SDFs."""
    return np.maximum(d1, d2)


def csg_difference(d1: Array, d2: Array) -> Array:
    """Boolean difference d1 \ d2 (e.g., room d1 minus obstacle d2)."""
    return np.maximum(d1, -d2)


def closest_boundary_point(sdf: ScalarField, x: Array, fd_eps: float = 1e-5) -> Array:
    """
    Projects x onto the boundary dOmega via x_bar = x - sdf(x) * grad(sdf)(x),
    using central finite differences to approximate the SDF gradient.
    """
    d = sdf(x)
    dx = np.array([fd_eps, 0.0])
    dy = np.array([0.0, fd_eps])
    gx = (sdf(x + dx) - sdf(x - dx)) / (2.0 * fd_eps)
    gy = (sdf(x + dy) - sdf(x - dy)) / (2.0 * fd_eps)
    grad = np.stack([gx, gy], axis=-1)
    norm = np.linalg.norm(grad, axis=-1, keepdims=True)
    grad = np.where(norm > 1e-12, grad / norm, 0.0)
    return x - d[..., None] * grad


# =============================================================================
# 3. WALK ON SPHERES SOLVER (2D LAPLACE & POISSON, SAWHNEY & CRANE 2020)
# =============================================================================

def _ensure_2d_points(points: Array) -> Tuple[Array, bool]:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        return pts[None, :], True
    return pts, False


def _sample_unit_circle(n: int, rng: np.random.Generator) -> Array:
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
    return np.stack([np.cos(theta), np.sin(theta)], axis=-1)


def _walk_from_points(
    problem: Problem,
    start_pts: Array,
    eps: float,
    max_steps: int,
    rng: np.random.Generator,
) -> Array:
    """
    Runs one WoS trajectory per starting point in start_pts (shape (K, 2)).
    Returns single-sample estimates u_hat of shape (K,).
    """
    K = start_pts.shape[0]
    x = start_pts.copy()
    estimates = np.zeros(K, dtype=np.float64)
    active = np.ones(K, dtype=bool)
    has_source = problem.f is not None

    for _ in range(max_steps):
        if not np.any(active):
            break

        idx = np.where(active)[0]
        x_act = x[idx]
        d = np.abs(problem.sdf(x_act))

        # Stopping criterion inside the epsilon-shell
        done_mask = d <= eps
        if np.any(done_mask):
            done_idx = idx[done_mask]
            x_bar = closest_boundary_point(problem.sdf, x[done_idx])
            estimates[done_idx] += problem.g(x_bar)
            active[done_idx] = False

        # Remaining active walks
        cont_mask = ~done_mask
        if not np.any(cont_mask):
            break

        cont_idx = idx[cont_mask]
        R = d[cont_mask]
        x_cont = x[cont_idx]
        n_cont = len(cont_idx)

        # Source term contribution on the disk B(x, R):
        # Uniform disk sampling r = R * sqrt(u) => weight = -(R^2 / 4) * ln(u) * f(y)
        if has_source:
            u_rad = np.maximum(rng.uniform(0.0, 1.0, size=n_cont), 1e-15)
            r = R * np.sqrt(u_rad)
            dirs_src = _sample_unit_circle(n_cont, rng)
            y = x_cont + r[:, None] * dirs_src
            green_weight = -0.25 * (R ** 2) * np.log(u_rad)
            estimates[cont_idx] += green_weight * problem.f(y)

        # Uniform jump onto the boundary of the largest inscribed disk of radius R
        dirs_step = _sample_unit_circle(n_cont, rng)
        x[cont_idx] = x_cont + R[:, None] * dirs_step

    # Fallback boundary projection if max_steps is reached
    if np.any(active):
        rem_idx = np.where(active)[0]
        x_bar = closest_boundary_point(problem.sdf, x[rem_idx])
        estimates[rem_idx] += problem.g(x_bar)

    return estimates


def solve_wos(
    problem: Problem,
    points: Array,
    n_walks: int = 256,
    eps: float = 1e-4,
    max_steps: int = 512,
    seed: Optional[int] = None,
    return_std: bool = False,
):
    """
    Estimates the PDE solution u(x) for Laplace or Poisson at given 2D query points.
    """
    pts, is_single = _ensure_2d_points(points)
    M = pts.shape[0]
    rng = np.random.default_rng(seed)

    # Replicate M query points into M * n_walks parallel walks
    start_pts = np.repeat(pts, n_walks, axis=0)
    raw = _walk_from_points(problem, start_pts, eps=eps, max_steps=max_steps, rng=rng)
    walks = raw.reshape(M, n_walks)

    mean = np.mean(walks, axis=1)
    if return_std:
        std = np.std(walks, axis=1, ddof=1) / np.sqrt(n_walks) if n_walks > 1 else np.zeros(M)
        return (mean[0], std[0]) if is_single else (mean, std)
    return mean[0] if is_single else mean


# =============================================================================
# 4. GRADIENT ESTIMATOR (2D, WITH CONTROL VARIATES — EQ. 13, 14, 17)
# =============================================================================

def estimate_gradient(
    problem: Problem,
    points: Array,
    n_walks: int = 256,
    eps: float = 1e-4,
    max_steps: int = 512,
    use_control_variate: bool = True,
    seed: Optional[int] = None,
) -> Array:
    """
    Estimates the spatial gradient grad u(x) in 2D at virtually no extra cost over u(x).
    Estimator (Sawhney & Crane 2020, Sec. 3.1 & 4.1.2):
        grad u(x0) = E[ (2 / R) * (u_hat(x1) - u_bar(x0)) * nu1 ] + source_term
    """
    pts, is_single = _ensure_2d_points(points)
    M = pts.shape[0]
    rng = np.random.default_rng(seed)

    R0 = np.abs(problem.sdf(pts))  # (M,)
    total_walks = M * n_walks

    # First step x1 sampled uniformly on the circle of radius R0 around x0
    nu1 = _sample_unit_circle(total_walks, rng)  # (M*N, 2)
    R0_rep = np.repeat(R0, n_walks)
    pts_rep = np.repeat(pts, n_walks, axis=0)
    x1 = pts_rep + R0_rep[:, None] * nu1

    # Estimate u(x1) via WoS
    u_x1 = _walk_from_points(problem, x1, eps=eps, max_steps=max_steps, rng=rng).reshape(M, n_walks)
    nu1_grid = nu1.reshape(M, n_walks, 2)

    # Control variate: subtract leave-one-out mean of u(x1) (independent of nu1)
    if use_control_variate and n_walks > 1:
        sum_u = np.sum(u_x1, axis=1, keepdims=True)
        baseline = (sum_u - u_x1) / (n_walks - 1)
    else:
        baseline = 0.0

    # Boundary gradient term: (2 / R0) * (u(x1) - baseline) * nu1
    boundary_grad = (2.0 / R0[:, None, None]) * (u_x1 - baseline)[:, :, None] * nu1_grid

    # Source gradient term on the first disk B(x0, R0) if f != None (Eq. 14 + App. B.1)
    if problem.f is not None:
        u_rad = np.maximum(rng.uniform(0.0, 1.0, size=total_walks), 1e-15)
        sqrt_u = np.sqrt(u_rad)
        r = R0_rep * sqrt_u
        nu_y = _sample_unit_circle(total_walks, rng)
        y = pts_rep + r[:, None] * nu_y
        # pi * R^2 * grad_x G(x0, y) = (R / 2) * (1/sqrt(u) - sqrt(u)) * nu_y
        weight_src = 0.5 * R0_rep * (1.0 / sqrt_u - sqrt_u) * problem.f(y)
        source_grad = (weight_src[:, None] * nu_y).reshape(M, n_walks, 2)
    else:
        source_grad = 0.0

    grad_est = np.mean(boundary_grad + source_grad, axis=1)  # (M, 2)
    return grad_est[0] if is_single else grad_est


# =============================================================================
# 5. SANITY CHECK (ANALYTICAL HARMONIC SOLUTION)
# =============================================================================

if __name__ == "__main__":
    # Harmonic test: u(x, y) = x^2 - y^2 => -Delta u = 0, grad u = (2x, -2y)
    pb = Problem(
        sdf=lambda x: sdf_disk(x, center=(0.0, 0.0), radius=1.0),
        g=lambda x: x[..., 0] ** 2 - x[..., 1] ** 2,
        exact=lambda x: x[..., 0] ** 2 - x[..., 1] ** 2,
    )
    test_pt = np.array([[0.3, -0.4], [-0.2, 0.5]])
    u_est = solve_wos(pb, test_pt, n_walks=4096, seed=42)
    g_est = estimate_gradient(pb, test_pt, n_walks=4096, seed=42)

    print("Exact u :", pb.exact(test_pt))
    print("WoS u   :", np.round(u_est, 4))
    print("Exact grad:\n", np.stack([2 * test_pt[:, 0], -2 * test_pt[:, 1]], axis=-1))
    print("WoS grad  :\n", np.round(g_est, 4))
