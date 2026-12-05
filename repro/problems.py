r"""Problems of track B (reproduction), published in the shared ``Problem`` format.

* :func:`layered_material` -- reference problem of the plan:
      alpha(x) = 1 + A sin(2 pi k x) on [0,1]^2,  div(alpha grad u) = 0,
      exact solution u(x, y) = int_0^x 1/alpha / int_0^1 1/alpha  (depends on x only).
  Hardness knobs: A -> 1 (contrast (1+A)/(1-A) explodes) and k (frequency).
* :func:`manufactured_variable` -- variable alpha AND source AND screening with a known solution,
  to test every term of the delta-tracking estimator.
* :func:`checker_material` -- 2D oscillating alpha, no exact solution (pretty pictures only).
"""
from __future__ import annotations

import numpy as np

from wos import geometry as geo
from wos.core_ext import Problem

PI = np.pi


# ----------------------------------------------------------------------------- layered material
def _antiderivative_inv_1_plus_A_sin(theta, A):
    r"""Continuous antiderivative of 1/(1 + A sin t), |A| < 1, vanishing at 0."""
    q = np.sqrt(1.0 - A * A)
    m = np.round(theta / (2 * PI))                 # whole periods, each contributes 2 pi / q
    th = theta - 2 * PI * m                        # in [-pi, pi]: tan(th/2) has no branch jump inside
    return 2 * PI / q * m + 2.0 / q * (np.arctan((np.tan(th / 2) + A) / q) - np.arctan(A / q))


def layered_material(A=0.5, k=2, eps_shift=0.0):
    r"""alpha(x) = 1 + A sin(2 pi k x) on the unit square, f = 0, sigma = 0, Dirichlet data = exact.

    Exact solution (k integer):  u(x) = sqrt(1 - A^2) / (2 pi k) * Phi(2 pi k x),
    with Phi the antiderivative of 1/(1 + A sin) -- i.e. u'(x) = sqrt(1-A^2) / alpha(x).
    """
    if not (0 <= abs(A) < 1):
        raise ValueError("need |A| < 1")
    w = 2 * PI * k
    q = np.sqrt(1 - A * A)

    alpha = lambda x: 1.0 + A * np.sin(w * x[:, 0])
    grad_alpha = lambda x: np.stack([A * w * np.cos(w * x[:, 0]), np.zeros(len(x))], axis=1)
    lap_alpha = lambda x: -A * w * w * np.sin(w * x[:, 0])
    exact = lambda x: q / w * _antiderivative_inv_1_plus_A_sin(w * x[:, 0], A)
    exact_grad = lambda x: np.stack([q / alpha(x), np.zeros(len(x))], axis=1)

    # sigma'(x) = 1/2 (alpha''/alpha - alpha'^2 / (2 alpha^2)) depends on x only: exact bounds
    xs = np.linspace(0, 1, 200_001)[:, None] * np.array([[1.0, 0.0]]) + np.array([[0.0, 0.5]])
    a, ga, la = alpha(xs), grad_alpha(xs)[:, 0], lap_alpha(xs)
    sp_ = 0.5 * (la / a - 0.5 * ga ** 2 / a ** 2)
    return Problem(sdf=geo.box(), alpha=alpha, grad_alpha=grad_alpha, lap_alpha=lap_alpha,
                   f=None, sigma=None, g=exact, exact=exact, exact_grad=exact_grad,
                   name=f"layered_A{A:g}_k{k}",
                   meta=dict(A=A, k=k, contrast=(1 + abs(A)) / (1 - abs(A)),
                             sigma_prime_bounds=(float(sp_.min()), float(sp_.max()))))


# ----------------------------------------------------------------------------- manufactured solution
def manufactured_variable(beta=0.5, sigma0=0.0, k=1):
    r"""div(alpha grad u) - sigma u = -f on [0,1]^2 with
        alpha = 1 + beta sin(2 pi k x) sin(2 pi k y),   sigma = sigma0 (1 + x),
        u = sin(pi x) sin(pi y) + x + y/2   (so g != 0),
    and f computed analytically:  f = -(alpha Lap u + grad alpha . grad u) + sigma u.
    """
    w = 2 * PI * k
    alpha = lambda x: 1.0 + beta * np.sin(w * x[:, 0]) * np.sin(w * x[:, 1])
    grad_alpha = lambda x: beta * w * np.stack([np.cos(w * x[:, 0]) * np.sin(w * x[:, 1]),
                                                np.sin(w * x[:, 0]) * np.cos(w * x[:, 1])], axis=1)
    lap_alpha = lambda x: -2 * w * w * beta * np.sin(w * x[:, 0]) * np.sin(w * x[:, 1])
    sigma = (lambda x: sigma0 * (1.0 + x[:, 0])) if sigma0 else None
    sig = lambda x: sigma0 * (1.0 + x[:, 0])
    u = lambda x: np.sin(PI * x[:, 0]) * np.sin(PI * x[:, 1]) + x[:, 0] + 0.5 * x[:, 1]
    du = lambda x: np.stack([PI * np.cos(PI * x[:, 0]) * np.sin(PI * x[:, 1]) + 1.0,
                             PI * np.sin(PI * x[:, 0]) * np.cos(PI * x[:, 1]) + 0.5], axis=1)
    lap_u = lambda x: -2 * PI * PI * np.sin(PI * x[:, 0]) * np.sin(PI * x[:, 1])
    f = lambda x: -(alpha(x) * lap_u(x) + np.sum(grad_alpha(x) * du(x), axis=1)) + sig(x) * u(x)
    return Problem(sdf=geo.box(), alpha=alpha, grad_alpha=grad_alpha, lap_alpha=lap_alpha,
                   sigma=sigma, f=f, g=u, exact=u, exact_grad=du,
                   name=f"manufactured_b{beta:g}_s{sigma0:g}_k{k}")


# ----------------------------------------------------------------------------- pretty picture
def checker_material(A=0.8, k=3, f0=0.0):
    r"""alpha = 1 + A sin(2 pi k x) sin(2 pi k y), u = 1 on the left wall, 0 elsewhere (+ optional f = f0)."""
    w = 2 * PI * k
    alpha = lambda x: 1.0 + A * np.sin(w * x[:, 0]) * np.sin(w * x[:, 1])
    grad_alpha = lambda x: A * w * np.stack([np.cos(w * x[:, 0]) * np.sin(w * x[:, 1]),
                                             np.sin(w * x[:, 0]) * np.cos(w * x[:, 1])], axis=1)
    lap_alpha = lambda x: -2 * w * w * A * np.sin(w * x[:, 0]) * np.sin(w * x[:, 1])
    g = lambda x: np.clip(1.0 - x[:, 0] / 1e-3, 0, 1)   # 1 on x=0, 0 on the other walls
    return Problem(sdf=geo.box(), alpha=alpha, grad_alpha=grad_alpha, lap_alpha=lap_alpha,
                   f=f0 if f0 else None, g=g, name=f"checker_A{A:g}_k{k}")
