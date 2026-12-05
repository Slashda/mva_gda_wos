"""Test problems with closed-form solutions, in the shared ``Problem`` format.

They are meant as unit tests and sanity checks for everybody's solver (WoS, FD, discretised walks).
Pass ``exact`` / ``exact_grad`` to compute errors.
"""
from __future__ import annotations

import numpy as np

from . import geometry as geo
from .core_ext import Problem

PI = np.pi


def laplace_square():
    """Delta u = 0 on [0,1]^2 with u = e^x cos(y) (harmonic)."""
    u = lambda x: np.exp(x[:, 0]) * np.cos(x[:, 1])
    du = lambda x: np.stack([np.exp(x[:, 0]) * np.cos(x[:, 1]), -np.exp(x[:, 0]) * np.sin(x[:, 1])], axis=1)
    return Problem(sdf=geo.box(), g=u, exact=u, exact_grad=du, name="laplace_square")


def laplace_disk(m=3):
    """Delta u = 0 in the unit disk with u = r^m cos(m theta) = Re(z^m)."""
    def u(x):
        z = x[:, 0] + 1j * x[:, 1]
        return np.real(z ** m)

    def du(x):
        z = x[:, 0] + 1j * x[:, 1]
        dz = m * z ** (m - 1)           # u_x = Re(f'), u_y = -Im(f')
        return np.stack([np.real(dz), -np.imag(dz)], axis=1)
    return Problem(sdf=geo.disk((0, 0), 1.0), g=u, exact=u, exact_grad=du,
                   bbox=(-1, 1, -1, 1), name=f"laplace_disk_m{m}",
                   closest=lambda x: x / np.linalg.norm(x, axis=1, keepdims=True))


def poisson_square(sigma=0.0):
    """Delta u - sigma u = -f on [0,1]^2 with u = sin(pi x) sin(pi y), g = 0."""
    u = lambda x: np.sin(PI * x[:, 0]) * np.sin(PI * x[:, 1])
    du = lambda x: PI * np.stack([np.cos(PI * x[:, 0]) * np.sin(PI * x[:, 1]),
                                  np.sin(PI * x[:, 0]) * np.cos(PI * x[:, 1])], axis=1)
    f = lambda x: (2 * PI ** 2 + sigma) * u(x)
    name = "poisson_square" if sigma == 0 else f"screened_poisson_square_s{sigma:g}"
    return Problem(sdf=geo.box(), sigma=sigma if sigma else None, f=f, g=0.0, exact=u, exact_grad=du, name=name)


def poisson_square_shifted(sigma=0.0):
    """Same as poisson_square but u = sin(pi x) sin(pi y) + x + 2 y, so that g != 0 (tests both terms)."""
    base = poisson_square(sigma)
    u = lambda x: base.exact(x) + x[:, 0] + 2 * x[:, 1]
    du = lambda x: base.exact_grad(x) + np.array([1.0, 2.0])
    f = lambda x: (2 * PI ** 2 + sigma) * base.exact(x) + sigma * (x[:, 0] + 2 * x[:, 1])
    return Problem(sdf=geo.box(), sigma=sigma if sigma else None, f=f, g=u, exact=u, exact_grad=du,
                   name=base.name + "_shifted")


def stratified(A=0.5, k=2):
    """Layered material of track B for track A (``baselines/problems.get_stratified``).

    alpha(x) = 1 + A sin(2 pi k x1) on [0,1]^2, sigma = f = 0, u = g = F(x1)/F(1) with
    F(x) = int_0^x dt / alpha(t), in closed form (see ``repro.problems.layered_material``).
    f and sigma are returned as zero callables so that code expecting callables works as is.
    """
    from repro.problems import layered_material
    pb = layered_material(A, k)
    zero = lambda x: np.zeros(len(x))
    pb.f, pb.sigma = zero, zero
    return pb
