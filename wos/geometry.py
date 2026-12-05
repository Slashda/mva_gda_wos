"""2D signed distance functions (SDF) and CSG helpers.

Convention (shared by the whole group)
--------------------------------------
* An SDF is a callable ``sdf(x) -> d`` with ``x`` of shape ``(N, 2)`` and ``d`` of shape ``(N,)``.
* ``d < 0`` inside the domain, ``d > 0`` outside, ``|d|`` = distance to the boundary.
* WoS only needs ``|sdf(x)|`` (radius of the largest empty ball) and the closest boundary
  point (for the Dirichlet data); :func:`closest_point` gives it for any SDF.

Exact SDFs are used for primitives (disk, box, segment, polygon). Boolean operations
(union / intersection / difference) return a *lower bound* of the true distance in some
regions, which is still safe for WoS: a smaller ball is still empty, the walk only takes
a few more steps.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "disk", "box", "annulus", "segment", "polygon", "capsule",
    "union", "intersection", "difference", "complement", "translate",
    "comb", "corridor", "closest_point", "sdf_grad", "inside",
]


def _xy(x):
    x = np.asarray(x, dtype=float)
    return x.reshape(-1, 2)


# ----------------------------------------------------------------------------- primitives
def disk(center=(0.0, 0.0), radius=1.0):
    c = np.asarray(center, float)

    def sdf(x):
        return np.linalg.norm(_xy(x) - c, axis=1) - radius
    return sdf


def box(lo=(0.0, 0.0), hi=(1.0, 1.0)):
    """Axis-aligned rectangle [lo_x, hi_x] x [lo_y, hi_y] (exact SDF)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c, h = 0.5 * (lo + hi), 0.5 * (hi - lo)

    def sdf(x):
        q = np.abs(_xy(x) - c) - h
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside_ = np.minimum(np.max(q, axis=1), 0.0)
        return outside + inside_
    return sdf


def annulus(center=(0.0, 0.0), r_in=0.5, r_out=1.0):
    c = np.asarray(center, float)

    def sdf(x):
        r = np.linalg.norm(_xy(x) - c, axis=1)
        return np.maximum(r - r_out, r_in - r)
    return sdf


def segment(a, b):
    """Unsigned distance to the segment [a, b] (useful for thin obstacles / cracks)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    L2 = ab @ ab

    def dist(x):
        p = _xy(x) - a
        t = np.clip(p @ ab / L2, 0.0, 1.0)
        return np.linalg.norm(p - t[:, None] * ab, axis=1)
    return dist


def capsule(a, b, radius):
    """Thick segment (rounded rectangle) -- handy for walls / obstacles."""
    d = segment(a, b)
    return lambda x: d(x) - radius


def polygon(vertices):
    """Exact SDF of a simple polygon given as an (n, 2) array of vertices (any orientation)."""
    V = np.asarray(vertices, float)
    A, B = V, np.roll(V, -1, axis=0)

    def sdf(x):
        x = _xy(x)
        d2 = np.full(len(x), np.inf)
        sign = np.ones(len(x))
        for a, b in zip(A, B):
            e, w = b - a, x - a
            t = np.clip(w @ e / (e @ e), 0.0, 1.0)
            d2 = np.minimum(d2, np.sum((w - t[:, None] * e) ** 2, axis=1))
            # winding test (even-odd) -- Inigo Quilez' formulation
            c1 = x[:, 1] >= a[1]
            c2 = x[:, 1] < b[1]
            c3 = e[0] * w[:, 1] > e[1] * w[:, 0]
            flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
            sign[flip] *= -1.0
        return sign * np.sqrt(d2)
    return sdf


# ----------------------------------------------------------------------------- CSG
def union(*sdfs):
    return lambda x: np.min([s(x) for s in sdfs], axis=0)


def intersection(*sdfs):
    return lambda x: np.max([s(x) for s in sdfs], axis=0)


def complement(sdf):
    return lambda x: -sdf(x)


def difference(a, *bs):
    """a minus (b1 U b2 U ...) -- e.g. a room with obstacles."""
    return intersection(a, *[complement(b) for b in bs])


def translate(sdf, offset):
    o = np.asarray(offset, float)
    return lambda x: sdf(_xy(x) - o)


# ----------------------------------------------------------------------------- ready-made domains
def comb(n_teeth=8, tooth_width=0.03, tooth_depth=0.6, lo=(0.0, 0.0), hi=(1.0, 1.0)):
    """Unit square with thin slots cut from the top: fine geometric detail (for FD aliasing, C2)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    W, H = hi - lo
    slots = []
    for i in range(n_teeth):
        cx = lo[0] + (i + 0.5) * W / n_teeth
        slots.append(box((cx - tooth_width / 2, hi[1] - tooth_depth * H), (cx + tooth_width / 2, hi[1] + 1.0)))
    return difference(box(lo, hi), *slots)


def corridor(length=1.0, width=0.1, room=0.4):
    """Two square rooms joined by a straight corridor (for the navigation track, N3)."""
    left = box((0.0, 0.0), (room, room))
    right = box((room + length, 0.0), (2 * room + length, room))
    mid = box((room - 1e-9, room / 2 - width / 2), (room + length + 1e-9, room / 2 + width / 2))
    return union(left, mid, right)


# ----------------------------------------------------------------------------- queries
def sdf_grad(sdf, x, h=1e-6):
    """Central-difference gradient of an SDF (unit outward normal near the boundary)."""
    x = _xy(x)
    ex, ey = np.array([h, 0.0]), np.array([0.0, h])
    g = np.stack([sdf(x + ex) - sdf(x - ex), sdf(x + ey) - sdf(x - ey)], axis=1) / (2 * h)
    n = np.linalg.norm(g, axis=1, keepdims=True)
    return g / np.maximum(n, 1e-14)


def closest_point(sdf, x, d=None):
    """Projection of x on the zero level set: x - sdf(x) * grad(sdf)(x)."""
    x = _xy(x)
    if d is None:
        d = sdf(x)
    return x - d[:, None] * sdf_grad(sdf, x)


def inside(sdf, x):
    return sdf(_xy(x)) < 0.0
