r"""wos.core_ext -- extensions of the shared ``wos/core.py`` needed by track B (2D, NumPy, CPU).

``wos/core.py`` (shared, written by C) is **not modified**. This module builds on it:

* :class:`Problem` *is* ``wos.core.Problem`` (subclass) with optional extra fields
  (``exact_grad``, ``bbox``, ``name``, ``closest``, ``meta``) and helpers. Scalars given for
  ``g``, ``f``, ``alpha``, ``sigma``, ``lap_alpha`` are wrapped into callables, so a track-B
  problem can be passed as is to ``wos.core.solve_wos`` / ``wos.core.estimate_gradient``.
* the closest-point projection is ``wos.core.closest_boundary_point``.
* :func:`solve` complements ``wos.core.solve_wos`` with what the experiments of track B need:
  screened Poisson (constant sigma), number of steps per walk (cost), standard errors, per-walk
  samples, gradient with control variates for screened problems and the value control variate.
  For plain Laplace / Poisson both solvers estimate the same quantity (see ``tests/test_interop.py``).

PDE (same convention as ``wos/core.py``):

    -div(alpha grad u) + sigma u = f    in Omega,        u = g    on dOmega.

Variable coefficients (delta tracking, weight windows) live in ``repro/delta_tracking.py`` and
reuse the same :class:`Problem`.

Typical use
-----------
>>> from wos import geometry as geo
>>> from wos.core_ext import Problem, solve
>>> pb = Problem(sdf=geo.box(), g=lambda x: x[:, 0])          # Laplace, u = x
>>> res = solve(pb, [[0.3, 0.5]], n_walks=4096, grad=True)
>>> res.value, res.stderr, res.grad
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Union

import numpy as np

from . import core as _core
from . import geometry as geo
from . import kernels as K

Field = Union[None, float, Callable[[np.ndarray], np.ndarray]]

__all__ = ["Problem", "WoSResult", "solve", "trace_walk", "eval_field", "grid_points", "Const"]


# =============================================================================== Problem
class Const:
    """A constant field as a callable (``Const(2.0)(x) -> [2., 2., ...]``).

    Lets scalar coefficients be passed to code that calls ``problem.f(x)`` directly (the shared
    ``wos.core`` solvers), while :attr:`Problem.constant_coefficients` can still tell that the
    coefficient is constant."""

    def __init__(self, value: float):
        self.value = float(value)

    def __call__(self, x):
        return np.full(len(np.asarray(x, float).reshape(-1, 2)), self.value)

    def __repr__(self):
        return f"Const({self.value:g})"


def _is_const(v) -> bool:
    return v is None or isinstance(v, Const) or np.isscalar(v)


def eval_field(v: Field, x: np.ndarray, default: float = 0.0) -> np.ndarray:
    """Evaluate a coefficient given as None / scalar / callable at points x (N, 2) -> (N,)."""
    if v is None:
        return np.full(len(x), default, dtype=float)
    if callable(v):
        return np.asarray(v(x), dtype=float).reshape(len(x))
    return np.full(len(x), float(v))


@dataclass
class Problem(_core.Problem):
    r"""``wos.core.Problem`` + optional fields used by track B.

    Inherited (``wos.core``): sdf, g, f, alpha, grad_alpha, lap_alpha, sigma, exact.
    Each field is ``None`` (default value), a scalar (wrapped into :class:`Const`) or a
    vectorised callable ``x (N,2) -> (N,)`` (``grad_alpha`` and ``exact_grad`` return ``(N,2)``).

    exact_grad : exact gradient if known
    bbox       : (xmin, xmax, ymin, ymax) used for plots / grids / bounds on sigma'
    name       : label
    closest    : optional exact closest-point map (default: ``wos.core.closest_boundary_point``)
    meta       : free dict (e.g. ``sigma_prime_bounds`` for delta tracking)
    """
    exact_grad: Optional[Callable] = None
    bbox: tuple = (0.0, 1.0, 0.0, 1.0)
    name: str = ""
    closest: Optional[Callable] = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in ("g", "f", "alpha", "sigma", "lap_alpha"):
            v = getattr(self, name)
            if v is not None and not callable(v):
                setattr(self, name, Const(v))

    # --- convenience evaluators ------------------------------------------------
    def alpha_(self, x):
        return eval_field(self.alpha, x, 1.0)

    def sigma_(self, x):
        return eval_field(self.sigma, x, 0.0)

    def f_(self, x):
        return eval_field(self.f, x, 0.0)

    def g_(self, x):
        return eval_field(self.g, x, 0.0)

    def grad_alpha_(self, x):
        if self.grad_alpha is None:
            if not _is_const(self.alpha):
                raise ValueError("alpha is variable: grad_alpha must be provided")
            return np.zeros((len(x), 2))
        return np.asarray(self.grad_alpha(x), float).reshape(len(x), 2)

    def lap_alpha_(self, x):
        if self.lap_alpha is None:
            if not _is_const(self.alpha):
                raise ValueError("alpha is variable: lap_alpha must be provided")
            return np.zeros(len(x))
        return eval_field(self.lap_alpha, x)

    def closest_(self, x, d=None):
        if self.closest is not None:
            return self.closest(x)
        return _core.closest_boundary_point(self.sdf, np.asarray(x, float).reshape(-1, 2))

    def boundary_value(self, x, d=None):
        """g at the closest boundary point (what a walk 'grabs' in the epsilon-shell)."""
        return self.g_(self.closest_(x, d))

    @property
    def constant_coefficients(self) -> bool:
        return _is_const(self.alpha) and _is_const(self.sigma)

    @property
    def has_source(self) -> bool:
        return self.f is not None and not (isinstance(self.f, Const) and self.f.value == 0)


def grid_points(problem: Problem, n: int = 64, bbox=None):
    """Regular n x n grid on the bbox; returns X, Y (n, n), points (n*n, 2) and the inside mask."""
    x0, x1, y0, y1 = bbox or problem.bbox
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel()], axis=1)
    mask = problem.sdf(P) < 0
    return X, Y, P, mask


# =============================================================================== results
@dataclass
class WoSResult:
    value: np.ndarray                 # (P,)    mean estimate of u
    stderr: np.ndarray                # (P,)    standard error of the mean
    grad: Optional[np.ndarray] = None         # (P, 2)
    grad_stderr: Optional[np.ndarray] = None  # (P, 2)
    steps: Optional[np.ndarray] = None        # (P,)  mean number of steps (distance queries) per walk
    samples: Optional[np.ndarray] = None      # (P, N) per-walk estimates of u
    grad_samples: Optional[np.ndarray] = None  # (P, N, 2)
    time: float = 0.0
    info: dict = field(default_factory=dict)


# =============================================================================== walks
def _check_constant(problem: Problem):
    if not problem.constant_coefficients:
        raise ValueError("wos.core_ext.solve handles constant alpha / sigma only; "
                         "use repro.delta_tracking.solve_dt for variable coefficients")
    a = float(eval_field(problem.alpha, np.zeros((1, 2)), 1.0)[0])
    s = float(eval_field(problem.sigma, np.zeros((1, 2)), 0.0)[0])
    if a <= 0 or s < 0:
        raise ValueError("need alpha > 0 and sigma >= 0")
    return a, s


def _walk_batch(problem, x0, rng, eps, max_steps, sig_eff, a, need_first, roulette=1e-3):
    """Run M independent walks from x0 (M, 2) for  Delta u - sig_eff u = -f/a.

    Returns per-walk estimate, number of steps and (if need_first) the data of the first step
    needed by the gradient estimator: R0, nu0 (first direction), src0 (step-0 source sample),
    b0 (boundary weight of the first ball), started (walk not already in the eps-shell).
    """
    M = len(x0)
    acc = np.zeros(M)
    steps = np.zeros(M, dtype=np.int64)
    w = np.ones(M)
    pos = np.array(x0, dtype=float, copy=True)
    idx = np.arange(M)
    has_f = problem.has_source
    first = dict(R0=np.zeros(M), nu0=np.zeros((M, 2)), src0=np.zeros(M), b0=np.ones(M),
                 started=np.zeros(M, bool)) if need_first else None
    n_capped = 0

    for k in range(max_steps):
        if idx.size == 0:
            break
        d = problem.sdf(pos)
        R = np.abs(d)
        stop = R < eps
        if np.any(stop):
            ids = idx[stop]
            acc[ids] += w[stop] * problem.boundary_value(pos[stop], d[stop])
            keep = ~stop
            idx, pos, w, R = idx[keep], pos[keep], w[keep], R[keep]
            if idx.size == 0:
                break
        steps[idx] += 1
        lam = np.sqrt(sig_eff) * R
        # --- source term: one sample y ~ G^0/|G^0|, weight |G^0| * G^s/G^0 (exact, <= |G^0|)
        if has_f:
            s = K.sample_harmonic_green_radius(rng, idx.size)
            y = pos + (R * s)[:, None] * K.sample_circle(rng, idx.size)
            ratio = K.yukawa_green_ratio(s, lam) if sig_eff > 0 else 1.0
            src = w * (R ** 2 / 4.0) * ratio * problem.f_(y) / a
            acc[idx] += src
        # --- boundary term: jump uniformly on the sphere, weight 1/I0(lam)
        nu = K.sample_circle(rng, idx.size)
        b = K.inv_I0(lam) if sig_eff > 0 else np.ones(idx.size)
        if need_first and k == 0:
            first["R0"][idx] = R
            first["nu0"][idx] = nu
            first["src0"][idx] = src if has_f else 0.0
            first["b0"][idx] = b
            first["started"][idx] = True
        pos = pos + R[:, None] * nu
        w = w * b
        # --- Russian roulette on tiny weights (screened case only; unbiased)
        if sig_eff > 0:
            low = w < roulette
            if np.any(low):
                surv = rng.random(low.sum()) < w[low] / roulette
                wl = w[low]
                wl[surv] = roulette
                wl[~surv] = 0.0
                w[low] = wl
                alive = w > 0
                idx, pos, w = idx[alive], pos[alive], w[alive]
    else:
        n_capped = idx.size  # walks still alive after max_steps contribute their partial sum
    return acc, steps, first, n_capped


def solve(problem: Problem, x, n_walks: int = 1024, eps: float = 1e-4, grad: bool = False,
          control_variates: bool = True, rng=None, max_steps: int = 100_000,
          batch_size: int = 1 << 19, return_samples: bool = False) -> WoSResult:
    r"""WoS estimate of u (and optionally grad u) at points x (P, 2), constant coefficients.

    Value estimator (2020, eq. 8 + App. B for screened):
        u(x_k) ~ |G| f(y_k) + w(B) u(x_{k+1}),   x_{k+1} ~ U(dB(x_k)),  y_k ~ G/|G|

    Gradient estimator (2020, eqs. 13-14), first ball B(x0, R0):
        grad u ~ c_b (u(x1) - c) nu(x1) + (2R0/3) rho(y) (f(y) - f(x0)) nu(y),   y ~ |grad G0|
    where c_b = 2/R0 (Laplace) or lam/(R0 I1(lam)) (screened), rho = |grad G^s|/|grad G^0|.
    The constants c (and f(x0)) are control variates (2020, Sec. 4.1.2): any constant keeps the
    estimator unbiased since the normal integrates to zero. We use a leave-one-out mean of the
    other walks from the same point, i.e. the "running estimate" of the paper without ordering.
    The value control variate (2020, eq. 16) subtracts  w(B) grad_u_{-i} . (x1 - x0).
    """
    import time
    t0 = time.perf_counter()
    rng = np.random.default_rng(rng)
    a, s = _check_constant(problem)
    sig_eff = s / a
    x = np.asarray(x, float).reshape(-1, 2)
    P, N = len(x), int(n_walks)
    vals = np.empty((P, N))
    grads = np.zeros((P, N, 2)) if grad else None
    steps_all = np.empty((P, N))
    n_capped = 0

    # batches: whole points if they fit, otherwise split the walks of each point
    if N <= batch_size:
        per = max(1, batch_size // N)
        jobs = [(slice(i, min(i + per, P)), slice(0, N)) for i in range(0, P, per)]
    else:
        jobs = [(slice(i, i + 1), slice(j, min(j + batch_size, N)))
                for i in range(P) for j in range(0, N, batch_size)]

    for ps, ws in jobs:
        pts = x[ps]
        nb = ws.stop - ws.start
        x0 = np.repeat(pts, nb, axis=0)
        acc, st, first, cap = _walk_batch(problem, x0, rng, eps, max_steps, sig_eff, a, need_first=grad)
        n_capped += cap
        acc = acc.reshape(len(pts), nb)
        vals[ps, ws] = acc
        steps_all[ps, ws] = st.reshape(len(pts), nb)
        if grad:
            R0 = first["R0"].reshape(len(pts), nb)
            nu0 = first["nu0"].reshape(len(pts), nb, 2)
            b0 = first["b0"].reshape(len(pts), nb)
            started = first["started"].reshape(len(pts), nb)
            src0 = first["src0"].reshape(len(pts), nb)
            # estimate of u(x1) for each walk (the part of the walk after the first jump)
            u1 = np.where(started, (acc - src0) / np.maximum(b0, 1e-300), acc)
            R0s = np.where(started, R0, 1.0)
            lam0 = np.sqrt(sig_eff) * R0s
            cb = K.yukawa_boundary_grad_coeff(R0s, lam0) if sig_eff > 0 else 2.0 / R0s
            if control_variates and nb > 1:
                c = (u1.sum(axis=1, keepdims=True) - u1) / (nb - 1)      # leave-one-out mean
            else:
                c = 0.0
            gb = (cb * (u1 - c))[..., None] * nu0
            gs = np.zeros_like(gb)
            if problem.has_source:
                M = len(pts) * nb
                sg = K.sample_grad_green_radius(rng, M)
                dirg = K.sample_circle(rng, M)
                R0f = R0s.reshape(M)
                y = x0 + (R0f * sg)[:, None] * dirg
                rho = K.yukawa_grad_ratio(sg, np.sqrt(sig_eff) * R0f) if sig_eff > 0 else 1.0
                fy = problem.f_(y) / a
                fx = problem.f_(x0) / a if control_variates else 0.0
                gs = ((2.0 * R0f / 3.0) * rho * (fy - fx))[:, None] * dirg
                gs = gs.reshape(len(pts), nb, 2)
            gw = np.where(started[..., None], gb + gs, 0.0)
            grads[ps, ws] = gw
            if control_variates and nb > 1:
                # value CV uses the *plain* gradient samples of the other walks, which do not
                # depend on walk i at all -> the corrected value stays exactly unbiased
                gplain = np.where(started[..., None], (cb * u1)[..., None] * nu0 + gs, 0.0)
                gloo = (gplain.sum(axis=1, keepdims=True) - gplain) / (nb - 1)
                cv = b0 * np.einsum("pnk,pnk->pn", gloo, R0[..., None] * nu0)
                vals[ps, ws] = acc - np.where(started, cv, 0.0)

    res = WoSResult(
        value=vals.mean(axis=1),
        stderr=vals.std(axis=1, ddof=1) / np.sqrt(N) if N > 1 else np.full(P, np.nan),
        steps=steps_all.mean(axis=1),
        time=time.perf_counter() - t0,
        info=dict(eps=eps, n_walks=N, capped=n_capped, sigma_eff=sig_eff),
    )
    if grad:
        res.grad = grads.mean(axis=1)
        res.grad_stderr = grads.std(axis=1, ddof=1) / np.sqrt(N) if N > 1 else None
    if return_samples:
        res.samples = vals
        res.grad_samples = grads
    return res


# =============================================================================== visualisation helper
def trace_walk(problem: Problem, x0, eps: float = 1e-3, rng=None, max_steps: int = 10_000):
    """One plain WoS walk (Laplace); returns the list of centres (K, 2) and radii (K,)."""
    rng = np.random.default_rng(rng)
    p = np.asarray(x0, float).reshape(1, 2)
    centres, radii = [p[0].copy()], []
    for _ in range(max_steps):
        R = abs(problem.sdf(p)[0])
        radii.append(R)
        if R < eps:
            break
        p = p + R * K.sample_circle(rng, 1)
        centres.append(p[0].copy())
    return np.array(centres), np.array(radii)
