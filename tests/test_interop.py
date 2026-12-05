"""Track B on top of the shared wos/core.py: same Problem class, same primitives, same answers.
Run:  python -m pytest -q tests/"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wos import core  # noqa: E402  (shared module, not modified by track B)
from wos import geometry as geo, problems as P  # noqa: E402
from wos.core_ext import Problem, solve  # noqa: E402
from repro.problems import layered_material  # noqa: E402

PTS = np.array([[0.3, 0.5], [0.7, 0.2], [0.85, 0.8]])
ZMAX = 4.5


def test_problem_is_the_shared_problem():
    pb = layered_material(0.5, 2)
    assert isinstance(pb, core.Problem)
    pb2 = Problem(sdf=geo.box(), g=1.0)            # scalars are wrapped into callables
    assert np.allclose(pb2.g(PTS), 1.0) and pb2.constant_coefficients and not pb2.has_source


def test_geometry_wraps_shared_primitives():
    x = np.random.default_rng(0).random((500, 2)) * 1.4 - 0.2
    assert np.allclose(geo.box()(x), core.sdf_box(x))
    assert np.allclose(geo.disk((0.2, 0.3), 0.4)(x), core.sdf_disk(x, (0.2, 0.3), 0.4))
    assert np.allclose(geo.closest_point(geo.box(), x[:5]), core.closest_boundary_point(geo.box(), x[:5]))


@pytest.mark.parametrize("make", [P.laplace_square, P.poisson_square, P.poisson_square_shifted])
def test_shared_solve_wos_and_core_ext_solve_agree(make):
    pb = make()
    mC, sC = core.solve_wos(pb, PTS, n_walks=20_000, eps=1e-5, max_steps=10_000, seed=0, return_std=True)
    r = solve(pb, PTS, n_walks=20_000, eps=1e-5, rng=1)
    assert np.all(np.abs(mC - r.value) / np.hypot(sC, r.stderr) < ZMAX)
    assert np.all(np.abs(mC - pb.exact(PTS)) / sC < ZMAX)


def test_shared_gradient_on_track_b_problem():
    pb = P.laplace_square()
    gC = core.estimate_gradient(pb, PTS, n_walks=20_000, eps=1e-5, max_steps=10_000, seed=0)
    r = solve(pb, PTS, n_walks=20_000, eps=1e-5, rng=1, grad=True)
    # the shared estimator has no value control variate: allow 3x our standard error
    assert np.all(np.abs(gC - pb.exact_grad(PTS)) < ZMAX * 3 * r.grad_stderr)
