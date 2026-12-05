"""Tests of repro.scenes (capsule queries, multichannel renderer). Run:  python -m pytest -q tests/"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from repro.scenes import Capsules, PrimSet, Scene, render, _caps_numpy  # noqa: E402
from repro import paper_scenes as PS  # noqa: E402

ZMAX = 4.5


def test_accelerated_query_is_exact_near_curves_and_conservative_elsewhere():
    sc, chains, _ = PS.nautilus()
    caps = sc.sets[0].caps
    P = np.random.default_rng(0).random((4000, 2))
    d_acc, i_acc, _ = caps.query(P)
    d_ref, _, _ = _caps_numpy(P, caps.A, caps.B, caps.R)
    assert np.all(d_acc <= d_ref + 1e-12)                       # never larger than the truth
    near = d_ref < caps.safe_min
    assert np.allclose(d_acc[near], d_ref[near], atol=1e-12)    # exact where a walk can stop


def test_union_of_capsules_is_conservative_inside():
    sc, body, eyes = PS.octopus()
    P = np.random.default_rng(1).random((3000, 2))
    d = body.query(P)[0]
    inside = d < 0
    # an empty ball of radius |d| around an inside point must not contain outside points
    rng = np.random.default_rng(2)
    for x, r in zip(P[inside][:200], -d[inside][:200]):
        th = rng.random(64) * 2 * np.pi
        q = x + 0.999 * r * np.c_[np.cos(th), np.sin(th)]
        assert np.all(body.query(q)[0] <= 1e-12)


def test_render_2d_rgb_unbiased():
    # Laplace in the unit square with harmonic boundary data in each channel
    harm = lambda x: np.c_[x[:, 0], x[:, 0] ** 2 - x[:, 1] ** 2, np.exp(x[:, 0]) * np.cos(x[:, 1])]
    sc = Scene([], box=(np.zeros(2), np.ones(2)), box_colour=harm)
    P = np.array([[0.3, 0.6], [0.8, 0.2]])
    r = render(sc, P, spp=20_000, eps=1e-5, rng=0)
    assert np.all(np.abs(r.value - harm(P)) / r.stderr < ZMAX)


def test_render_3d_ball_unbiased():
    c = np.array([0.5, 0.5, 0.5])
    ball = Capsules(c[None], c[None], 0.5, accel=False)
    h = lambda x: (x[:, 0] + 2 * x[:, 1] - x[:, 2] + x[:, 0] * x[:, 1])[:, None]   # harmonic in 3D
    sc = Scene([], outer=PrimSet(ball, lambda x, i, t, s: h(x)), channels=1, dim=3)
    P = np.array([[0.5, 0.5, 0.5], [0.6, 0.3, 0.7]])
    r = render(sc, P, spp=20_000, eps=1e-5, rng=1)
    assert np.all(np.abs(r.value - h(P)) / r.stderr < ZMAX)


def test_fd_reference_matches_exact_poisson():
    from wos.problems import poisson_square
    for sigma in (0.0, 10.0):
        pb = poisson_square(sigma)                     # g = 0, exact u = sin(pi x) sin(pi y)
        u = PS.fd_reference(pb, 200)
        P = np.array([[0.3, 0.5], [0.7, 0.2], [0.5, 0.5]])
        assert np.allclose(u(P), pb.exact(P), atol=2e-4)
