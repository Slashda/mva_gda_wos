r"""Green's functions, Poisson kernels and samplers for a 2D disk B(c, R), evaluated at the centre.

PDE convention (same as Sawhney et al. 2022, eq. 1):  Delta u - sigma u = -f.

Everything is written with the dimensionless variables
    s   = |y - c| / R   in [0, 1]     (radius of the sample, relative to the ball)
    lam = sqrt(sigma) * R             (screening strength of the ball)

Harmonic case (sigma = 0)
    G(c, y)      = (1/2pi) log(1/s)                     |G| = int_B G = R^2 / 4
    grad_x G     = (1/2pi) (y-c)/r^2 (1 - s^2)          int_B |grad G| = 2R/3
    boundary     : u(c) = mean_{dB} u  + int_B f G           grad: (2/R) u(z) nu(z)

Yukawa / screened case (sigma > 0)
    G^s(c, y)    = (1/2pi) [K0(lam s) - K0(lam) I0(lam s) / I0(lam)]
    |G^s|        = (1 - 1/I0(lam)) / sigma
    P^s(c, z)    = 1 / (2 pi R I0(lam))     -> total boundary weight 1/I0(lam)
    grad_x P^s   = lam / (2 pi R^2 I1(lam)) nu           -> |dB| grad P = lam / (R I1(lam)) nu
    grad_x G^s   = (sqrt(sigma)/2pi) (y-c)/r [K1(lam s) - K1(lam) I1(lam s)/I1(lam)]

All Bessel functions are evaluated with the exponentially scaled versions (i0e, k0e, ...)
so that lam can go to several thousands without overflow.
"""
from __future__ import annotations

import numpy as np
from scipy import special as sp

LAM_SMALL = 1e-3   # below this, the screened kernels are replaced by their harmonic limit
TWO_PI = 2.0 * np.pi


# ----------------------------------------------------------------------------- direction samplers
def sample_circle(rng, n):
    """n unit vectors, uniform on the circle."""
    th = rng.random(n) * TWO_PI
    return np.stack([np.cos(th), np.sin(th)], axis=1)


def sample_disk_uniform(rng, n):
    """Uniform in the unit disk: returns (s, direction)."""
    return np.sqrt(rng.random(n)), sample_circle(rng, n)


# ----------------------------------------------------------------------------- harmonic kernels
def sample_harmonic_green_radius(rng, n):
    r"""s with density 4 s log(1/s) on [0,1], i.e. y ~ G(c, y)/|G|.
    With t = s^2 the density becomes -log t, the law of a product of two uniforms."""
    return np.sqrt(rng.random(n) * rng.random(n))


def harmonic_green(s):
    return np.log(1.0 / np.maximum(s, 1e-300)) / TWO_PI


def sample_grad_green_radius(rng, n):
    r"""s with density (3/2)(1 - s^2) on [0,1], i.e. y ~ |grad_x G(c, y)| / (2R/3).
    Inverse CDF of (3s - s^3)/2 = u, solved in closed form (trigonometric root)."""
    u = rng.random(n)
    return 2.0 * np.cos((np.arccos(-u) - TWO_PI) / 3.0)


# ----------------------------------------------------------------------------- Yukawa (screened) kernels
def inv_I0(lam):
    """1 / I0(lam) without overflow (boundary weight / non-absorption probability of a ball)."""
    lam = np.asarray(lam, float)
    return np.exp(-lam) / sp.i0e(lam)


def yukawa_volume(R, sigma):
    """|G^sigma| = int_B G^sigma(c, y) dy  (= R^2/4 when sigma -> 0)."""
    R = np.asarray(R, float)
    sigma = np.asarray(sigma, float)
    lam = np.sqrt(sigma) * R
    with np.errstate(divide="ignore", invalid="ignore"):
        val = -np.expm1(-lam - np.log(sp.i0e(lam))) / np.where(sigma > 0, sigma, 1.0)
    return np.where(lam < LAM_SMALL, R ** 2 / 4.0 * (1 - lam ** 2 / 16.0), val)


def yukawa_green(s, lam):
    """G^sigma(c, y) for a ball, as a function of s = r/R and lam = sqrt(sigma) R."""
    s = np.maximum(np.asarray(s, float), 1e-300)
    lam = np.asarray(lam, float)
    lam_ = np.maximum(lam, LAM_SMALL)
    t = lam_ * s
    corr = sp.k0e(lam_) * sp.i0e(t) / sp.i0e(lam_) * np.exp(t - 2.0 * lam_)
    val = (sp.k0e(t) * np.exp(-t) - corr) / TWO_PI
    return np.where(lam < LAM_SMALL, harmonic_green(s), np.maximum(val, 0.0))


def yukawa_green_ratio(s, lam):
    """G^sigma / G^0 in [0, 1]: importance weight when y is drawn from the harmonic Green density."""
    s = np.clip(np.asarray(s, float), 1e-300, 1 - 1e-15)
    return np.clip(yukawa_green(s, lam) / harmonic_green(s), 0.0, 1.0)


def yukawa_grad_ratio(s, lam):
    """|grad G^sigma| / |grad G^0| in [0, 1] (both at the centre of the ball)."""
    s = np.clip(np.asarray(s, float), 1e-300, 1 - 1e-15)
    lam = np.asarray(lam, float)
    lam_ = np.maximum(lam, LAM_SMALL)
    t = lam_ * s
    corr = sp.k1e(lam_) * sp.i1e(t) / sp.i1e(lam_) * np.exp(t - 2.0 * lam_)
    num = t * (sp.k1e(t) * np.exp(-t) - corr)
    val = num / (1.0 - s ** 2)
    return np.where(lam < LAM_SMALL, 1.0, np.clip(val, 0.0, 1.0))


def yukawa_boundary_grad_coeff(R, lam):
    """|dB| * grad_x P^sigma / nu = lam / (R I1(lam))  (-> 2/R when lam -> 0)."""
    R = np.asarray(R, float)
    lam = np.asarray(lam, float)
    lam_ = np.maximum(lam, LAM_SMALL)
    val = lam_ * np.exp(-lam_) / (R * sp.i1e(lam_))
    return np.where(lam < LAM_SMALL, 2.0 / R, val)


def _yukawa_cdf(s, lam, kappa_scaled):
    """Unnormalised radial CDF of G^sigma:  1 - t K1(t) - [K0(lam)/I0(lam)] t I1(t),  t = lam s."""
    t = lam * s
    tk1 = t * sp.k1e(t) * np.exp(-t)
    ti1 = t * sp.i1e(t) * np.exp(t - 2.0 * lam) * kappa_scaled
    return 1.0 - tk1 - ti1


def sample_yukawa_green_radius(rng, lam, n_iter=42):
    r"""s with density proportional to s G^sigma(s) on [0,1] (y ~ G^sigma/|G^sigma|), exact.

    The CDF is known in closed form (int t K0 = -t K1, int t I0 = t I1), we invert it by a
    vectorised bisection (42 halvings -> |error| < 3e-13). For lam < 1e-3 we use the harmonic
    sampler (the two laws coincide up to O(lam^2)).
    """
    lam = np.asarray(lam, float)
    n = lam.shape[0]
    out = sample_harmonic_green_radius(rng, n)
    big = lam >= LAM_SMALL
    if not np.any(big):
        return out
    L = lam[big]
    kappa_scaled = sp.k0e(L) / sp.i0e(L)
    total = -np.expm1(-L - np.log(sp.i0e(L)))           # 1 - 1/I0(lam)
    target = rng.random(L.shape[0]) * total
    lo = np.zeros_like(L)
    hi = np.ones_like(L)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        below = _yukawa_cdf(mid, L, kappa_scaled) < target
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    out[big] = 0.5 * (lo + hi)
    return out
