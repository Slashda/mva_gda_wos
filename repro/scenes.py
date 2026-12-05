r"""Concrete scenes of the two papers, rebuilt from scratch, plus a fast multichannel WoS renderer.

The data of the papers (octopus vector art, nautilus diffusion curves, frog CT scan, Stanford
bunny) are not distributed with them. We rebuild scenes *of the same nature* (exact geometry,
fine details, two-sided boundary data, RGB colours) and rerun the *same algorithms*.

Geometry = sets of **capsules** (segment [a, b] thickened by a radius r >= 0):
    * r > 0  : disks (a = b), thick strokes, tentacles, vessels, bones ...
    * r = 0  : polylines = curves with no interior (diffusion curves, two-sided data)
Distance queries are exact for each capsule; a union of capsules gives an exact distance outside
and a conservative (smaller) radius inside, which keeps WoS correct.

Acceleration: brute force in Numba (parallel), or a k-d tree on segment midpoints with an
*exactness check* (any segment not among the k candidates is at distance >= r_k - (h_max + r_max);
points that fail the check fall back to brute force). Without Numba everything still runs in
NumPy (slowly).

Renderer :func:`render` = plain WoS for  -Delta u = f  (2D) or  Delta u = 0  (2D / 3D), with
vector-valued (RGB) data: one walk gives the three channels at once.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy.spatial import cKDTree

try:
    from numba import njit, prange
    HAVE_NUMBA = True
except ImportError:          # pragma: no cover - pure NumPy fallback
    HAVE_NUMBA = False

    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

    prange = range

__all__ = ["Capsules", "PrimSet", "Scene", "render", "RenderResult",
           "catmull_rom_bezier", "bezier", "polyline_segments", "circle_packing",
           "hsv", "HAVE_NUMBA"]


# ============================================================================= numba kernels
@njit(parallel=True, cache=True)
def _caps_brute(P, A, B, Rad, out_d, out_i, out_t):
    n, D = P.shape
    m = A.shape[0]
    for q in prange(n):
        best = 1e300
        bi = -1
        bt = 0.0
        for j in range(m):
            L2 = 0.0
            wd = 0.0
            for c in range(D):
                e = B[j, c] - A[j, c]
                L2 += e * e
                wd += (P[q, c] - A[j, c]) * e
            t = 0.0
            if L2 > 0.0:
                t = wd / L2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
            d2 = 0.0
            for c in range(D):
                r = P[q, c] - A[j, c] - t * (B[j, c] - A[j, c])
                d2 += r * r
            d = np.sqrt(d2) - Rad[j]
            if d < best:
                best = d
                bi = j
                bt = t
        out_d[q] = best
        out_i[q] = bi
        out_t[q] = bt


@njit(parallel=True, cache=True)
def _caps_cand(P, cand, A, B, Rad, out_d, out_i, out_t):
    n, D = P.shape
    k = cand.shape[1]
    for q in prange(n):
        best = 1e300
        bi = -1
        bt = 0.0
        for kk in range(k):
            j = cand[q, kk]
            L2 = 0.0
            wd = 0.0
            for c in range(D):
                e = B[j, c] - A[j, c]
                L2 += e * e
                wd += (P[q, c] - A[j, c]) * e
            t = 0.0
            if L2 > 0.0:
                t = wd / L2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
            d2 = 0.0
            for c in range(D):
                r = P[q, c] - A[j, c] - t * (B[j, c] - A[j, c])
                d2 += r * r
            d = np.sqrt(d2) - Rad[j]
            if d < best:
                best = d
                bi = j
                bt = t
        out_d[q] = best
        out_i[q] = bi
        out_t[q] = bt


def _caps_numpy(P, A, B, Rad):
    """Pure NumPy fallback (loop over primitives)."""
    best = np.full(len(P), np.inf)
    bi = np.zeros(len(P), np.int64)
    bt = np.zeros(len(P))
    for j in range(len(A)):
        e = B[j] - A[j]
        L2 = e @ e
        t = np.clip((P - A[j]) @ e / L2, 0, 1) if L2 > 0 else np.zeros(len(P))
        d = np.linalg.norm(P - A[j] - t[:, None] * e, axis=1) - Rad[j]
        better = d < best
        best[better], bi[better], bt[better] = d[better], j, t[better]
    return best, bi, bt


# ============================================================================= capsule sets
class Capsules:
    """Set of capsules in 2D or 3D. ``query(P) -> (d, idx, t)``: min over capsules of
    |x - [a_j, b_j]| - r_j, the index of the closest capsule and the parameter t in [0, 1]."""

    def __init__(self, A, B=None, radius=0.0, accel="auto", k=16, big=0.02, safe_min=1e-2):
        A = np.ascontiguousarray(A, float)
        B = A.copy() if B is None else np.ascontiguousarray(B, float)
        self.A, self.B = A, B
        self.R = np.ascontiguousarray(np.broadcast_to(np.asarray(radius, float), (len(A),)).copy())
        self.dim = A.shape[1]
        self.n = len(A)
        half = 0.5 * np.linalg.norm(B - A, axis=1)
        if accel == "auto":
            accel = self.n > 256
        self.stats = dict(queries=0, fallback=0, conservative=0)
        self.tree = None
        if accel:
            # large capsules (few) are always tested; small ones go through the k-d tree
            is_big = half + self.R > big
            self.big_idx = np.flatnonzero(is_big)
            self.small_idx = np.flatnonzero(~is_big)
            sm = self.small_idx
            self.bound = float(half[sm].max() + self.R[sm].max()) if sm.size else 0.0
            self.tree = cKDTree(0.5 * (A[sm] + B[sm])) if sm.size else None
            self.k = min(k, sm.size)
            self.safe_min = safe_min

    def _brute(self, P, sel=None):
        A, B, R = (self.A, self.B, self.R) if sel is None else (self.A[sel], self.B[sel], self.R[sel])
        if HAVE_NUMBA:
            d = np.empty(len(P)); i = np.empty(len(P), np.int64); t = np.empty(len(P))
            _caps_brute(P, np.ascontiguousarray(A), np.ascontiguousarray(B), np.ascontiguousarray(R), d, i, t)
        else:
            d, i, t = _caps_numpy(P, A, B, R)
        if sel is not None:
            i = sel[i]
        return d, i, t

    def query(self, P):
        r"""Distance d (signed min over capsules), closest capsule and parameter t.

        With the k-d tree, a candidate answer is *certified* when no other segment can be closer
        (d <= r_k - bound). Otherwise, far from the curves we return the conservative radius
        r_k - bound (a smaller empty ball: WoS stays exact, the walk only takes a smaller step);
        close to the curves (where a walk may stop) we fall back to brute force."""
        P = np.ascontiguousarray(P, float)
        self.stats["queries"] += len(P)
        if self.tree is None or not HAVE_NUMBA:
            return self._brute(P)
        sm = self.small_idx
        rk, cand = self.tree.query(P, k=self.k, workers=-1)
        if self.k == 1:
            rk, cand = rk[:, None], cand[:, None]
        d = np.empty(len(P)); i = np.empty(len(P), np.int64); t = np.empty(len(P))
        _caps_cand(P, np.ascontiguousarray(sm[cand], np.int64), self.A, self.B, self.R, d, i, t)
        lb = rk[:, -1] - self.bound                 # lower bound for all non-candidates
        bad = d > lb
        if np.any(bad):
            cons = bad & (lb >= self.safe_min) & (lb >= 0.5 * d)
            d[cons] = lb[cons]
            self.stats["conservative"] += int(cons.sum())
            brute = bad & ~cons
            if np.any(brute):
                self.stats["fallback"] += int(brute.sum())
                d[brute], i[brute], t[brute] = self._brute(P[brute], sm)
        if self.big_idx.size:
            db, ib, tb = self._brute(P, self.big_idx)
            better = db < d
            d[better], i[better], t[better] = db[better], ib[better], tb[better]
        return d, i, t

    def side(self, P, idx):
        """2D only: sign of cross(b - a, x - a) (left = +1), for two-sided curves."""
        e = self.B[idx] - self.A[idx]
        w = P - self.A[idx]
        return np.sign(e[:, 0] * w[:, 1] - e[:, 1] * w[:, 0])


# ============================================================================= scenes
@dataclass
class PrimSet:
    """A group of capsules sharing one colouring rule.

    colour(x, idx, t, side) -> (M, C): Dirichlet data at the boundary point closest to x.
    side: +1 / -1 (outside / inside for thick capsules, left / right for r = 0 curves).
    """
    caps: Capsules
    colour: Callable
    side_mode: str = "sdf"         # 'sdf' (sign of the distance) or 'cross' (curves, r = 0)
    name: str = ""


@dataclass
class Scene:
    r"""Domain = box minus (or inside) primitive sets.

    * ``box`` = (lo, hi) arrays: outer boundary (u = box_colour on it), or None.
    * ``sets`` : list of :class:`PrimSet`; walks stop on any of them.
    * ``outer`` : optional PrimSet whose *inside* is the domain (e.g. the skin of an animal);
      distance = -d (conservative radius for a union of capsules).
    The radius of the empty ball at x is the min of all distances (always a valid lower bound).
    """
    sets: list
    box: Optional[tuple] = None
    box_colour: Optional[Callable] = None
    outer: Optional[PrimSet] = None
    channels: int = 3
    dim: int = 2
    name: str = ""
    meta: dict = field(default_factory=dict)

    def radius(self, x):
        n = len(x)
        R = np.full(n, np.inf)
        who = np.full(n, -2, np.int64)          # -1 = box, -3 = outer, k = sets[k]
        aux = {}
        if self.box is not None:
            lo, hi = self.box
            db = np.min(np.concatenate([x - lo, hi - x], axis=1), axis=1)
            R, who = db, np.full(n, -1, np.int64)
        if self.outer is not None:
            d, i, t = self.outer.caps.query(x)
            do = -d
            better = do < R
            R = np.where(better, do, R); who[better] = -3
            aux["outer"] = (d, i, t)
        for k, s in enumerate(self.sets):
            d, i, t = s.caps.query(x)
            ad = np.abs(d)
            better = ad < R
            R = np.where(better, ad, R); who[better] = k
            aux[k] = (d, i, t)
        aux["who"] = who
        return R, aux

    def boundary(self, x, aux):
        who = aux["who"]
        out = np.zeros((len(x), self.channels))
        m = who == -1
        if np.any(m):
            out[m] = self.box_colour(x[m])
        m = who == -3
        if np.any(m):
            d, i, t = (a[m] for a in aux["outer"])
            out[m] = self.outer.colour(x[m], i, t, -np.ones(m.sum()))
        for k, s in enumerate(self.sets):
            m = who == k
            if not np.any(m):
                continue
            d, i, t = (a[m] for a in aux[k])
            side = s.caps.side(x[m], i) if s.side_mode == "cross" else np.where(d >= 0, 1.0, -1.0)
            out[m] = s.colour(x[m], i, t, side)
        return out

    def inside_mask(self, x):
        """Points of the domain (outside every r > 0 obstacle that is a hole, inside the outer set)."""
        ok = np.ones(len(x), bool)
        if self.outer is not None:
            ok &= self.outer.caps.query(x)[0] < 0
        return ok


def _subset(aux, m):
    out = {}
    for key, v in aux.items():
        out[key] = tuple(a[m] for a in v) if isinstance(v, tuple) else v[m]
    return out


# ============================================================================= renderer
@dataclass
class RenderResult:
    value: np.ndarray          # (P, C)
    stderr: np.ndarray         # (P, C)
    steps: np.ndarray          # (P,)  mean distance queries per walk
    time: float
    spp: int


def _sample_sphere(rng, n, dim):
    if dim == 2:
        th = rng.random(n) * 2 * np.pi
        return np.stack([np.cos(th), np.sin(th)], 1)
    v = rng.standard_normal((n, dim))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def render(scene: Scene, pts, spp: int = 16, eps: float = 1e-4, source: Optional[Callable] = None,
           rng=None, max_steps: int = 100_000, chunk: int = 1 << 20) -> RenderResult:
    r"""Plain WoS, vector-valued, for  -Delta u = f  in the domain of ``scene`` (f = ``source``,
    2D only) and u = boundary colours on its boundary. If ``source.sample(rng, n) -> (y, pdf)``
    exists, the source is importance sampled (useful for small, bright sources). Returns mean, standard error and the mean
    number of distance queries per walk for each point."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(rng)
    sampler = getattr(source, "sample", None)      # optional: y, pdf = source.sample(rng, n)
    pts = np.asarray(pts, float).reshape(-1, scene.dim)
    P, C = len(pts), scene.channels
    val = np.zeros((P, C)); se = np.zeros((P, C)); steps = np.zeros(P)
    per = max(1, chunk // spp)
    for i0 in range(0, P, per):
        pc = pts[i0:i0 + per]
        nw = len(pc) * spp
        x = np.repeat(pc, spp, axis=0)
        acc = np.zeros((nw, C)); st = np.zeros(nw); idx = np.arange(nw)
        for _ in range(max_steps):
            R, aux = scene.radius(x)
            stop = R < eps
            if np.any(stop):
                acc[idx[stop]] += scene.boundary(x[stop], _subset(aux, stop))
                keep = ~stop
                idx, x, R = idx[keep], x[keep], R[keep]
                if idx.size == 0:
                    break
            st[idx] += 1
            if source is not None and sampler is not None:
                # importance sampling of the source itself (2020, Sec. 4.2.2 / Fig. 9):
                # y ~ p (independent of the ball), contribution G(x, y) f(y) / p(y) if y in B(x, R)
                y, pdf = sampler(rng, idx.size)
                r = np.linalg.norm(y - x, axis=1)
                G = np.where(r < R, np.log(R / np.maximum(r, 1e-300)) / (2 * np.pi), 0.0)
                acc[idx] += (G / pdf)[:, None] * source(y)
            elif source is not None:
                s = np.sqrt(rng.random(idx.size) * rng.random(idx.size))   # y ~ G / |G|
                y = x + (R * s)[:, None] * _sample_sphere(rng, idx.size, 2)
                acc[idx] += (R ** 2 / 4.0)[:, None] * source(y)
            x = x + R[:, None] * _sample_sphere(rng, idx.size, scene.dim)
        a = acc.reshape(len(pc), spp, C)
        val[i0:i0 + per] = a.mean(1)
        se[i0:i0 + per] = a.std(1, ddof=1) / np.sqrt(spp) if spp > 1 else np.nan
        steps[i0:i0 + per] = st.reshape(len(pc), spp).mean(1)
    return RenderResult(val, se, steps, time.perf_counter() - t0, spp)


# ============================================================================= curve & colour tools
def bezier(P0, P1, P2, P3, n=32):
    """Points of a cubic Bezier curve (n + 1 points)."""
    t = np.linspace(0, 1, n + 1)[:, None]
    return ((1 - t) ** 3) * P0 + 3 * ((1 - t) ** 2) * t * P1 + 3 * (1 - t) * t * t * P2 + t ** 3 * P3


def catmull_rom_bezier(pts, closed=False):
    """Control points of the C1 cubic Bezier chain through ``pts`` (Catmull-Rom tangents).
    Returns an array (n_seg, 4, dim)."""
    p = np.asarray(pts, float)
    if closed:
        q = np.concatenate([p[-1:], p, p[:2]])
    else:
        q = np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    segs = []
    for i in range(1, len(q) - 2):
        b0, b3 = q[i], q[i + 1]
        b1 = b0 + (q[i + 1] - q[i - 1]) / 6.0
        b2 = b3 - (q[i + 2] - q[i]) / 6.0
        segs.append([b0, b1, b2, b3])
    return np.array(segs)


def polyline_segments(ctrl, n_per=48):
    """Discretise a Bezier chain (n_seg, 4, dim) into short segments.
    Returns A, B (m, dim) and u0, u1 (m,): curve parameter in [0, 1] at both ends."""
    pts = [bezier(*c, n=n_per)[:-1] for c in ctrl]
    pts.append(ctrl[-1, 3][None])
    pts = np.concatenate(pts)
    u = np.linspace(0, 1, len(pts))
    return pts[:-1], pts[1:], u[:-1], u[1:]


def hsv(h, s=0.75, v=0.95):
    """Vectorised HSV -> RGB (h in [0, 1))."""
    h = np.asarray(h, float) % 1.0
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    v = np.broadcast_to(v, h.shape); p = np.broadcast_to(p, h.shape)
    q = np.broadcast_to(q, h.shape); t = np.broadcast_to(t, h.shape)
    r = np.choose(i, [v, q, p, p, t, v]); g = np.choose(i, [t, v, v, q, p, p]); b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], -1)


def circle_packing(n_max=900, r_max=0.12, r_min=0.0015, gap=0.004, box=((0, 0), (1, 1)), q=1.08,
                   tries=4000, seed=0):
    """Random 'Apollonian-like' packing: radii decrease geometrically (factor q); each disk is
    placed at a random free spot (no overlap, not touching the box). Power-law size distribution
    -> features at every scale, like the 'tiny features' test of Sawhney & Crane 2020 (Fig. 14)."""
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
    C, Rr = np.zeros((0, 2)), np.zeros(0)
    r = r_max
    while r >= r_min and len(Rr) < n_max:
        placed = 0
        for _ in range(tries):
            c = lo + r + gap + rng.random(2) * (hi - lo - 2 * (r + gap))
            if len(Rr) == 0 or np.all(np.linalg.norm(C - c, axis=1) - Rr - r > gap):
                C = np.vstack([C, c]); Rr = np.append(Rr, r); placed += 1
                if placed >= max(1, int(2 * (r_max / r) ** 0.9)) or len(Rr) >= n_max:
                    break
        r /= q
    return C, Rr
