"""Sanity tests for the shared helpers and track B. Run:  python -m pytest -q tests/"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wos import geometry as geo, kernels as K, problems as P  # noqa: E402
from wos.core_ext import solve  # noqa: E402
from repro.problems import layered_material, manufactured_variable  # noqa: E402
from repro.delta_tracking import solve_dt, sigma_prime  # noqa: E402

PTS = np.array([[0.3, 0.5], [0.7, 0.2], [0.85, 0.8]])
ZMAX = 4.5   # |z| above this is a bug, not bad luck


def test_sdf_box_and_closest_point():
    sdf = geo.box()
    x = np.array([[0.5, 0.5], [0.1, 0.4], [0.95, 0.95]])
    assert np.allclose(sdf(x), [-0.5, -0.1, -0.05])
    xb = geo.closest_point(sdf, np.array([[0.1, 0.4]]))
    assert np.allclose(xb, [[0.0, 0.4]], atol=1e-6)


def test_polygon_sdf_matches_box():
    sq = geo.polygon([[0, 0], [1, 0], [1, 1], [0, 1]])
    x = np.random.default_rng(0).random((200, 2)) * 1.4 - 0.2
    assert np.allclose(sq(x), geo.box()(x), atol=1e-12)


@pytest.mark.parametrize("lam", [0.01, 1.0, 10.0])
def test_yukawa_volume_and_sampler(lam):
    vol = integrate.quad(lambda r: 2 * np.pi * r * K.yukawa_green(np.array([r]), np.array(lam))[0], 0, 1,
                         points=[1 / lam], limit=200)[0]
    assert abs(vol - K.yukawa_volume(1.0, lam ** 2)) < 1e-6 * max(vol, 1e-3)
    m = integrate.quad(lambda r: 2 * np.pi * r * r * K.yukawa_green(np.array([r]), np.array(lam))[0], 0, 1,
                       points=[1 / lam], limit=200)[0] / vol
    s = K.sample_yukawa_green_radius(np.random.default_rng(1), np.full(100_000, lam))
    assert abs(s.mean() - m) < 5 * s.std() / np.sqrt(s.size)


def test_layered_exact_solution():
    for A, k in [(0.5, 2), (0.95, 5)]:
        pb = layered_material(A, k)
        xs = np.c_[np.linspace(0, 1, 9), np.full(9, 0.5)]
        ref = [np.sqrt(1 - A * A) * integrate.quad(lambda t: 1 / (1 + A * np.sin(2 * np.pi * k * t)), 0, x, limit=400)[0]
               for x in xs[:, 0]]
        assert np.allclose(pb.exact(xs), ref, atol=1e-10)


def test_sigma_prime_is_Upp_over_U():
    pb = layered_material(0.7, 3)
    x, h = np.linspace(0.1, 0.9, 5), 1e-4
    Pt = lambda xx: np.c_[xx, np.full_like(xx, 0.5)]
    U = lambda xx: np.sqrt(pb.alpha_(Pt(xx))) * pb.exact(Pt(xx))
    upp = (U(x + h) - 2 * U(x) + U(x - h)) / h ** 2
    assert np.allclose(upp / U(x), sigma_prime(pb, Pt(x)), rtol=1e-4, atol=1e-2)


@pytest.mark.parametrize("make", [P.laplace_square, P.poisson_square, lambda: P.poisson_square_shifted(20.0)])
def test_wos_constant_unbiased(make):
    pb = make()
    r = solve(pb, PTS, n_walks=20_000, grad=True, rng=0, eps=1e-5)
    assert np.all(np.abs((r.value - pb.exact(PTS)) / r.stderr) < ZMAX)
    assert np.all(np.abs((r.grad - pb.exact_grad(PTS)) / r.grad_stderr) < ZMAX)


@pytest.mark.parametrize("make", [lambda: layered_material(0.5, 2), lambda: manufactured_variable(0.5, 5.0)])
def test_delta_tracking_unbiased(make):
    pb = make()
    for kw in [dict(), dict(source="every_step"), dict(weight_window=(0.5, 1.5))]:
        r = solve_dt(pb, PTS, n_walks=8000, rng=1, eps=1e-5, **kw)
        assert np.all(np.abs((r.value - pb.exact(PTS)) / r.stderr) < ZMAX), kw
    r = solve_dt(pb, PTS, n_walks=8000, rng=2, grad=True)
    assert np.all(np.abs((r.grad - pb.exact_grad(PTS)) / r.grad_stderr) < ZMAX)
