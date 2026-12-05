r"""Rebuilt versions of the concrete scenes of Sawhney & Crane 2020 and Sawhney et al. 2022.

The original assets are not distributed with the papers; every scene below is procedural, with
exact geometry (capsules / Bezier chains), and reproduces the *setting* of one figure:

=====================  =================================  ======================================
paper figure           original data                      here
=====================  =================================  ======================================
2020 Fig. 14           packing of disks, random colours   :func:`fractal_disks`
2020 Fig. 13           octopus vector art                 :func:`octopus`
2020 Fig. 16           nautilus diffusion curves          :func:`nautilus`
2020 Fig. 18           frog CT scan, 3.3M triangles (3D)  :func:`frog3d` (procedural, 3D)
2022 Fig. 5            rectangle, one term at a time      :func:`terms_problems`
2022 Fig. 17           bunny, alpha_1 / alpha_2           :func:`ww_problem`
2022 Fig. 20           disk, RGB g, f, alpha, sigma       :func:`dc_variable`
=====================  =================================  ======================================
"""
from __future__ import annotations

import numpy as np

from wos.core_ext import Problem
from wos import geometry as geo
from .scenes import (Capsules, PrimSet, Scene, catmull_rom_bezier, polyline_segments, hsv,
                     circle_packing)

TAU = 2 * np.pi


def _mix(c0, c1, s):
    s = np.clip(np.asarray(s, float), 0, 1)[:, None]
    return (1 - s) * np.asarray(c0, float) + s * np.asarray(c1, float)


# ============================================================================ 2020 Fig. 14
def fractal_disks(seed=3, n_max=900, r_min=0.0015):
    """Unit square with a power-law packing of disks; each disk gets a random bright colour,
    the square a smooth hue gradient. Returns (scene, centres, radii, colours)."""
    C, R = circle_packing(n_max=n_max, r_min=r_min, seed=seed)
    cols = hsv(np.random.default_rng(seed + 1).random(len(R)), 0.85, 0.95)
    caps = Capsules(C, C, R, accel=False)
    sc = Scene([PrimSet(caps, lambda x, i, t, s: cols[i], name="disks")],
               box=(np.zeros(2), np.ones(2)),
               box_colour=lambda x: hsv(0.42 + 0.22 * x[:, 0] - 0.1 * x[:, 1], 0.55, 0.92),
               name="fractal disks")
    return sc, C, R, cols


# ============================================================================ 2020 Fig. 13
def _tentacle(base, phi, length, curl, r0, n=70, wiggle=0.0, seed=0):
    s = np.linspace(0, 1, n)
    rng = np.random.default_rng(seed)
    th = phi + curl * s ** 2.2 + wiggle * np.sin(3 * TAU * s + rng.random() * TAU) * s
    ds = length / (n - 1)
    pts = base + np.cumsum(np.c_[np.cos(th), np.sin(th)] * ds, axis=0) - np.c_[np.cos(th[0]), np.sin(th[0])] * ds
    rad = r0 * (1 - s) ** 1.15 + 0.0025
    return pts, rad


def octopus():
    """Two-sided octopus silhouette in [0,1]^2 (capsules); eyes are two-sided disks.
    Inside: magenta shades; outside: cyan; square: deep blue. Returns (scene, octopus caps)."""
    A, B, Rr = [], [], []

    def add_chain(p, r):
        A.extend(p[:-1]); B.extend(p[1:]); Rr.extend(0.5 * (r[:-1] + r[1:]))

    # mantle: three overlapping capsules
    for a, b, r in [((0.50, 0.60), (0.50, 0.80), 0.125), ((0.50, 0.55), (0.50, 0.62), 0.10),
                    ((0.47, 0.83), (0.53, 0.83), 0.115)]:
        A.append(a); B.append(b); Rr.append(r)
    phis = np.deg2rad([-170, -145, -120, -100, -80, -60, -35, -10])
    curls = [-2.6, 2.4, -2.2, 2.6, -2.6, 2.2, -2.4, 2.6]
    lens = [0.42, 0.47, 0.42, 0.40, 0.40, 0.42, 0.47, 0.42]
    for j, (phi, cu, L) in enumerate(zip(phis, curls, lens)):
        base = np.array([0.5 + 0.07 * np.cos(phi), 0.52 + 0.05 * np.sin(phi)])
        p, r = _tentacle(base, phi, L, cu, 0.042, wiggle=0.35, seed=j)
        add_chain(p, r)
    body = Capsules(np.array(A), np.array(B), np.array(Rr), accel="auto")
    eyesC = np.array([[0.445, 0.665], [0.555, 0.665]])
    eyes = Capsules(eyesC, eyesC, np.array([0.03, 0.03]), accel=False)

    def body_col(x, i, t, side):
        inner = _mix([0.98, 0.45, 0.70], [0.78, 0.04, 0.42], (0.75 - x[:, 1]) / 0.6)
        outer = _mix([0.62, 0.90, 0.98], [0.35, 0.72, 0.95], (0.8 - x[:, 1]) / 0.8)
        return np.where(side[:, None] < 0, inner, outer)

    def eye_col(x, i, t, side):
        return np.where(side[:, None] < 0, np.array([0.08, 0.05, 0.12]), np.array([1.0, 0.97, 0.9]))

    sc = Scene([PrimSet(body, body_col, name="body"), PrimSet(eyes, eye_col, name="eyes")],
               box=(np.zeros(2), np.ones(2)),
               box_colour=lambda x: _mix([0.05, 0.25, 0.55], [0.15, 0.55, 0.80], x[:, 1]),
               name="octopus")
    return sc, body, eyes


# ============================================================================ 2020 Fig. 16
def _spiral(theta, c, r0, b):
    r = r0 * np.exp(b * theta)
    return c + np.c_[r * np.cos(theta), r * np.sin(theta)]


def nautilus(n_per=40):
    """Diffusion-curve nautilus: a logarithmic-spiral shell wall + septa, all cubic Bezier chains
    with two-sided colours (left / right, interpolated along the curve) and a few point-like
    sources ("sparkles"). Returns (scene, list of Bezier chains, source function)."""
    c, r0, b = np.array([0.50, 0.47]), 0.43, np.log(3.0) / TAU
    chains, colours = [], []
    # shell wall: spiral from the centre to the aperture
    th = np.linspace(-6.0 * np.pi, 0.0, 110)
    chains.append(catmull_rom_bezier(_spiral(th, c, r0, b)))
    colours.append(dict(L0=[0.95, 0.55, 0.20], L1=[0.98, 0.93, 0.80], R0=[0.30, 0.20, 0.35], R1=[0.55, 0.65, 0.80]))
    # aperture lip
    p0, p1 = _spiral(np.array([0.0]), c, r0, b)[0], _spiral(np.array([-TAU]), c, r0, b)[0]
    lip = np.array([p0, 0.5 * (p0 + p1) + np.array([0.05, 0.02]), p1])
    chains.append(catmull_rom_bezier(lip))
    colours.append(dict(L0=[0.98, 0.93, 0.80], L1=[0.95, 0.80, 0.55], R0=[0.55, 0.65, 0.80], R1=[0.55, 0.65, 0.80]))
    # septa: from the outer whorl to the previous one, bulging backwards
    for k, t in enumerate(np.linspace(-2.0 * TAU - 0.2, -0.35, 30)):
        a, z = _spiral(np.array([t]), c, r0, b)[0], _spiral(np.array([t - TAU]), c, r0, b)[0]
        mid = 0.5 * (a + z)
        tang = _spiral(np.array([t - np.pi - 0.3]), c, r0, b)[0] - mid
        m = mid + 0.55 * tang
        chains.append(catmull_rom_bezier(np.array([a, 0.5 * (a + m), m, 0.5 * (m + z), z])))
        warm = hsv(np.array([0.05 + 0.006 * k]), 0.55, 0.98)[0]
        colours.append(dict(L0=warm, L1=[0.99, 0.96, 0.88], R0=[0.62, 0.38, 0.22], R1=[0.85, 0.65, 0.45]))
    # inner spiral (second, thinner line inside the shell)
    th2 = np.linspace(-5.0 * np.pi, -0.15, 90)
    chains.append(catmull_rom_bezier(_spiral(th2, c, 0.93 * r0, b)))
    colours.append(dict(L0=[0.85, 0.30, 0.25], L1=[0.98, 0.85, 0.70], R0=[0.98, 0.90, 0.75], R1=[0.92, 0.75, 0.55]))

    A, B, U0, U1, CID = [], [], [], [], []
    for j, ch in enumerate(chains):
        a, bb, u0, u1 = polyline_segments(ch, n_per)
        A.append(a); B.append(bb); U0.append(u0); U1.append(u1); CID.append(np.full(len(a), j))
    A, B, U0, U1, CID = map(np.concatenate, (A, B, U0, U1, CID))
    caps = Capsules(A, B, 0.0, accel=True, k=12)
    L0 = np.array([c_["L0"] for c_ in colours]); L1 = np.array([c_["L1"] for c_ in colours])
    R0 = np.array([c_["R0"] for c_ in colours]); R1 = np.array([c_["R1"] for c_ in colours])

    def col(x, i, t, side):
        cid = CID[i]
        u = (U0[i] + t * (U1[i] - U0[i]))[:, None]
        left = (1 - u) * L0[cid] + u * L1[cid]
        right = (1 - u) * R0[cid] + u * R1[cid]
        return np.where(side[:, None] > 0, left, right)

    stars = np.array([[0.83, 0.86], [0.90, 0.78], [0.76, 0.93], [0.93, 0.92], [0.12, 0.12], [0.86, 0.66]])
    amp = np.array([1.0, 0.6, 0.8, 0.5, 0.7, 0.45])
    W_STAR, A_STAR = 0.006, 1.5e3

    def source(y):
        d2 = ((y[:, None, :] - stars[None]) ** 2).sum(-1)
        s = (amp[None] * np.exp(-d2 / (2 * W_STAR ** 2))).sum(1) * A_STAR
        return s[:, None] * np.array([1.0, 0.95, 0.8])[None]

    def sample(rng, n):
        # y ~ mixture of the Gaussian stars (pdf returned): importance sampling of f, 2020 Sec. 4.2.2
        pi = amp / amp.sum()
        j = rng.choice(len(stars), size=n, p=pi)
        y = stars[j] + W_STAR * rng.standard_normal((n, 2))
        d2 = ((y[:, None, :] - stars[None]) ** 2).sum(-1)
        pdf = (pi[None] * np.exp(-d2 / (2 * W_STAR ** 2))).sum(1) / (2 * np.pi * W_STAR ** 2)
        return y, pdf
    source.sample = sample

    sc = Scene([PrimSet(caps, col, side_mode="cross", name="curves")],
               box=(np.zeros(2), np.ones(2)),
               box_colour=lambda x: _mix([0.42, 0.40, 0.45], [0.62, 0.62, 0.66], x[:, 1]),
               name="nautilus")
    sc.meta.update(chains=chains, colours=colours, stars=stars)
    return sc, chains, source


# ============================================================================ 2020 Fig. 18 (3D)
def frog3d(seed=2):
    r"""Procedural frog-like organism in 3D, built from capsules.

    * skin = union of capsules (trunk, head, 4 legs, toes): the domain is its interior, u = 0;
    * holes = skeleton (spine vertebrae, skull, limb bones; u = 0.35), organs (u = -0.3),
      arteries (u = +1) and veins (u = -1): thin random branching vessels (radius 2-6e-3).
    Returns (scene, dict of parts)."""
    rng = np.random.default_rng(seed)
    yc = 0.30
    A, B, Rr = [], [], []

    def caps(a, b, r):
        A.append(a); B.append(b); Rr.append(r)

    xs = np.linspace(0.30, 0.64, 8)
    rad = 0.085 + 0.04 * np.sin(np.pi * (xs - 0.30) / 0.34)
    for i in range(7):
        caps([xs[i], yc, 0], [xs[i + 1], yc, 0], 0.5 * (rad[i] + rad[i + 1]))
    caps([0.64, yc, 0.0], [0.74, yc, 0.0], 0.095)
    caps([0.74, yc, -0.01], [0.83, yc, -0.015], 0.055)
    legs = []
    for sgn in (+1, -1):
        fl = [[0.60, yc + sgn * 0.07, -0.03], [0.66, yc + sgn * 0.19, -0.03], [0.75, yc + sgn * 0.24, -0.03]]
        hl = [[0.34, yc + sgn * 0.08, -0.03], [0.22, yc + sgn * 0.22, -0.03], [0.36, yc + sgn * 0.31, -0.03],
              [0.20, yc + sgn * 0.37, -0.03]]
        for pts, r0, r1 in [(fl, 0.032, 0.018), (hl, 0.05, 0.022)]:
            rr = np.linspace(r0, r1, len(pts))
            for i in range(len(pts) - 1):
                caps(pts[i], pts[i + 1], 0.5 * (rr[i] + rr[i + 1]))
            legs.append((np.array(pts), rr))
            tip = np.array(pts[-1])
            d = tip - np.array(pts[-2]); d /= np.linalg.norm(d)
            for ang in (-0.6, -0.2, 0.2, 0.6):
                c, s = np.cos(ang), np.sin(ang)
                dd = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], 0])
                caps(tip, tip + 0.06 * dd, 0.008)
    skin = Capsules(np.array(A, float), np.array(B, float), np.array(Rr), accel=False)

    def inside_skin(p, margin):
        return skin.query(np.atleast_2d(p))[0] < -margin

    HA, HB, HR, HV = [], [], [], []

    def hole(a, b, r, v):
        HA.append(a); HB.append(b); HR.append(r); HV.append(v)

    # skeleton: vertebrae, skull ring, limb bones
    for x in np.arange(0.31, 0.70, 0.028):
        hole([x, yc, 0.035], [x, yc, 0.035], 0.011, 0.35)
    for a in np.linspace(0, TAU, 14, endpoint=False):
        p = np.array([0.74, yc + 0.055 * np.cos(a), 0.02 + 0.04 * np.sin(a)])
        hole(p, p, 0.008, 0.35)
    for pts, rr in legs:
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            hole(a + 0.15 * (b - a), b - 0.15 * (b - a), 0.006, 0.35)
    # organs
    for c, r in [([0.50, yc - 0.035, -0.02], 0.035), ([0.42, yc + 0.04, -0.03], 0.028), ([0.58, yc + 0.0, -0.035], 0.022)]:
        hole(c, c, r, -0.3)
    # vessels: two random branching trees (arteries +1, veins -1) from the heart
    heart = np.array([0.585, yc, -0.005])

    def grow(p, d, r, v, depth):
        if depth == 0 or r < 0.0018:
            return
        L = 0.03 + 0.03 * rng.random()
        for _ in range(12):
            nd = d + 0.55 * rng.standard_normal(3); nd[2] *= 0.4; nd /= np.linalg.norm(nd)
            q = p + L * nd
            if inside_skin(q, r + 0.008):
                break
        else:
            return
        hole(p, q, r, v)
        nb = 2 if rng.random() < 0.45 else 1
        for _ in range(nb):
            grow(q, nd, r * (0.80 if nb == 2 else 0.93), v, depth - 1)

    for v, dirs in [(1.0, [(1, 0, 0), (-1, 0.2, 0), (-1, -0.2, 0), (0.2, 1, 0), (0.2, -1, 0)]),
                    (-1.0, [(-1, 0.4, 0.1), (-1, -0.4, 0.1), (1, 0.3, 0.1), (0.1, -1, 0.1), (0.1, 1, 0.1)])]:
        for d in dirs:
            d = np.array(d, float); d /= np.linalg.norm(d)
            grow(heart + 0.012 * d + np.array([0, 0, 0.006 * v]), d, 0.0058, v, 11)
    holes = Capsules(np.array(HA, float), np.array(HB, float), np.array(HR), accel=False)
    HV = np.array(HV)
    one = lambda v: (lambda x, i, t, s: np.full((len(x), 1), v))
    sc = Scene([PrimSet(holes, lambda x, i, t, s: HV[i][:, None], name="holes")],
               outer=PrimSet(skin, one(0.0), name="skin"), channels=1, dim=3, name="frog3d")
    return sc, dict(skin=skin, holes=holes, values=HV, legs=legs, heart=heart)


# ============================================================================ 2022 Fig. 5
def terms_problems(H=1.0, W=0.5):
    """Rectangle [0,W]x[0,H], g = 1. One term at a time (2022, Fig. 5; no drift term here).
    Returns an ordered dict name -> Problem."""
    sdf = geo.box((0, 0), (W, H))
    bbox = (0, W, 0, H)
    f_rect = lambda x: 40.0 * ((np.abs(x[:, 0] - W / 2) < 0.12 * W / 0.5) & (np.abs(x[:, 1] - H / 2) < 0.3 * H)).astype(float)
    a_lo, a_hi = 0.08, 1.0
    alpha = lambda x: a_lo + (a_hi - a_lo) * x[:, 1] / H                      # 1 at the top, small at the bottom
    galpha = lambda x: np.c_[np.zeros(len(x)), np.full(len(x), (a_hi - a_lo) / H)]
    sigma = lambda x: -1.0 + 11.0 * x[:, 1] / H                               # 10 at the top, -1 at the bottom
    return {
        r"$\Delta u = 0$": Problem(sdf, g=1.0, bbox=bbox),
        r"$\Delta u = -f$": Problem(sdf, g=1.0, f=f_rect, bbox=bbox),
        r"$\nabla\cdot(\alpha\nabla u) = -f$": Problem(sdf, alpha=alpha, grad_alpha=galpha, lap_alpha=0.0,
                                                       g=1.0, f=f_rect, bbox=bbox,
                                                       meta=dict(sigma_prime_bounds=(-0.25 * ((a_hi - a_lo) / H / a_lo) ** 2, 0.0))),
        r"$\Delta u - \sigma u = -f$": Problem(sdf, sigma=sigma, g=1.0, f=f_rect, bbox=bbox,
                                               meta=dict(sigma_prime_bounds=(-1.0, 10.0))),
    }, dict(f=f_rect, alpha=alpha, sigma=sigma)


# ============================================================================ 2022 Fig. 17
def _gauss_sum(centres, s, amp):
    C = np.asarray(centres, float)

    def a(x):
        d2 = ((x[:, None, :] - C[None]) ** 2).sum(-1)
        return 1.0 + amp * np.exp(-d2 / (2 * s * s)).sum(1)

    def ga(x):
        dx = x[:, None, :] - C[None]
        e = np.exp(-(dx ** 2).sum(-1) / (2 * s * s))
        return amp * (-(dx / (s * s)) * e[..., None]).sum(1)

    def la(x):
        dx = x[:, None, :] - C[None]
        r2 = (dx ** 2).sum(-1)
        e = np.exp(-r2 / (2 * s * s))
        return amp * ((r2 / s ** 4 - 2 / (s * s)) * e).sum(1)
    return a, ga, la


def ww_problem(kind="alpha1", amp=None):
    r"""2022 Fig. 17: div(alpha grad u) = -f on a square crop, g = 0, oriented periodic source.
    alpha_1 = one wide Gaussian bump, alpha_2 = lattice of narrow Gaussian bumps."""
    if kind == "alpha1":
        a, ga, la = _gauss_sum([[0.68, 0.45]], 0.22, 4.0 if amp is None else amp)
    else:
        C = [[x + (0.25 if j % 2 else 0.0), y] for j, y in enumerate(np.arange(0.1, 1.0, 0.27))
             for x in np.arange(0.1, 1.0, 0.5)]
        a, ga, la = _gauss_sum(C, 0.055, 4.0 if amp is None else amp)
    f = lambda x: 30.0 * (1.0 + np.sin(TAU * (1.2 * x[:, 0] - 1.6 * x[:, 1])))
    return Problem(geo.box(), alpha=a, grad_alpha=ga, lap_alpha=la, f=f, g=0.0, name=kind)


# ============================================================================ 2022 Fig. 20
def dc_variable(text_sigma=None, variable=True, channel=0):
    r"""2022 Fig. 20 on the unit disk centred at (0.5, 0.5), radius 0.5, one colour channel.

    g     : coloured arcs on the circle (red / green / blue / orange bumps)
    f     : red & blue sources (a split disk) near the top
    alpha : dark (small) blob in the centre      -> sharper source term
    sigma : text-shaped absorption ('Variable / Coefficients'), given as a callable
    variable=False gives the constant-coefficient version (alpha = 1, sigma = 0)."""
    c = np.array([0.5, 0.5])
    sdf = geo.disk(c, 0.5)
    arcs = [(0.25, [1.0, 0.25, 0.15]), (1.35, [0.15, 0.85, 0.30]), (2.4, [0.20, 0.35, 1.0]),
            (3.3, [1.0, 0.65, 0.10]), (4.3, [0.15, 0.85, 0.30]), (5.3, [1.0, 0.25, 0.15])]

    def g(x):
        th = np.arctan2(x[:, 1] - c[1], x[:, 0] - c[0]) % TAU
        out = np.zeros(len(x))
        for t0, col in arcs:
            d = np.angle(np.exp(1j * (th - t0)))
            out += col[channel] * np.exp(-0.5 * (d / 0.17) ** 4)
        return out

    sc_ = np.array([0.5, 0.67])

    def f(x):
        d = x - sc_
        r2 = (d ** 2).sum(1)
        blob = np.exp(-r2 / (2 * 0.075 ** 2))
        ang = np.arctan2(d[:, 1], d[:, 0])
        red = (np.sin(ang + 0.6) > 0).astype(float)
        col = np.where(red[:, None] > 0, [1.0, 0.0, 0.05], [0.0, 0.25, 1.0])
        return 260.0 * blob * col[:, channel]

    if not variable:
        return Problem(sdf, f=f, g=g, bbox=(0, 1, 0, 1), name="dc constant")
    A0, s0 = 0.85, 0.16      # alpha = 1 - A0 exp(-r^2 / 2 s0^2): small (0.15) in the centre
    ac = np.array([0.5, 0.62])

    def alpha(x):
        r2 = ((x - ac) ** 2).sum(1)
        return 1.0 - A0 * np.exp(-r2 / (2 * s0 ** 2))

    def galpha(x):
        d = x - ac
        e = np.exp(-(d ** 2).sum(1) / (2 * s0 ** 2))
        return A0 * e[:, None] * d / s0 ** 2

    def lalpha(x):
        d = x - ac
        r2 = (d ** 2).sum(1)
        e = np.exp(-r2 / (2 * s0 ** 2))
        return A0 * e * (2 / s0 ** 2 - r2 / s0 ** 4)

    return Problem(sdf, alpha=alpha, grad_alpha=galpha, lap_alpha=lalpha, sigma=text_sigma, f=f, g=g,
                   bbox=(0, 1, 0, 1), name="dc variable")


def text_field(lines=("Variable",), value=400.0, res=400, blur=1.5, box=(0.10, 0.90, 0.44, 0.58)):
    """Rasterise text with matplotlib and return a smooth callable sigma(x) (bilinear)."""
    import matplotlib
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter, map_coordinates
    fig = plt.figure(figsize=(4, 4), dpi=res / 4)
    fig.patch.set_facecolor("black")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    x0, x1, y0, y1 = box
    for k, s in enumerate(lines):
        ax.text(0.5 * (x0 + x1), y1 - (k + 0.5) * (y1 - y0) / len(lines), s, color="white",
                ha="center", va="center", fontsize=res / 7, fontweight="bold")
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., 0].astype(float) / 255.0
    plt.close(fig)
    img = gaussian_filter(img[::-1], blur)            # row 0 = y = 0
    n = img.shape[0]

    def sigma(x):
        return value * map_coordinates(img, [x[:, 1] * (n - 1), x[:, 0] * (n - 1)], order=1, mode="constant")
    sigma.image = img
    return sigma


# ============================================================================ helpers for the notebook
def fd_reference(pb: Problem, n=400):
    r"""Deterministic reference on the unit square: conservative 5-point finite differences for
    div(alpha grad u) - sigma u = -f, u = g = const on the boundary (alpha at the cell faces).
    Returns a function evaluating the (bilinear) interpolant. Only used as a ground truth."""
    import scipy.sparse as sps
    import scipy.sparse.linalg as spla
    from scipy.interpolate import RegularGridInterpolator
    h = 1.0 / (n + 1)
    s = np.arange(1, n + 1) * h
    X, Y = np.meshgrid(s, s, indexing="ij")
    P = np.c_[X.ravel(), Y.ravel()]
    a = lambda x, y: pb.alpha_(np.c_[x.ravel(), y.ravel()]).reshape(x.shape)
    aE, aW = a(X + h / 2, Y), a(X - h / 2, Y)
    aN, aS = a(X, Y + h / 2), a(X, Y - h / 2)
    g0 = float(pb.g_(np.zeros((1, 2)))[0])
    idx = np.arange(n * n).reshape(n, n)
    diag = (aE + aW + aN + aS) / h ** 2 + pb.sigma_(P).reshape(n, n)
    rows, cols, vals = [idx.ravel()], [idx.ravel()], [diag.ravel()]
    rhs = pb.f_(P).reshape(n, n).copy()
    for coef, di, dj in [(aE, 1, 0), (aW, -1, 0), (aN, 0, 1), (aS, 0, -1)]:
        I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        I2, J2 = I + di, J + dj
        ok = (I2 >= 0) & (I2 < n) & (J2 >= 0) & (J2 < n)
        rows.append(idx[ok]); cols.append(idx[I2[ok], J2[ok]]); vals.append(-coef[ok] / h ** 2)
        rhs[~ok] += coef[~ok] / h ** 2 * g0
    Amat = sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n))
    u = spla.spsolve(Amat.tocsc(), rhs.ravel()).reshape(n, n)
    full = np.full((n + 2, n + 2), g0); full[1:-1, 1:-1] = u
    grid = np.linspace(0, 1, n + 2)
    itp = RegularGridInterpolator((grid, grid), full)
    return lambda x: itp(np.clip(np.asarray(x, float), 0, 1))


def cross_bilateral(img, guide, radius=6, sigma_s=3.0, sigma_r=0.08, mask=None):
    r"""Joint (cross) bilateral filter: average the noisy image with weights given by the pixel
    distance and the *guide* difference. As in Sawhney & Crane (2020, Fig. 13), the guide is the
    boundary value at the closest point (the PDE analogue of an albedo map): it is noise-free and
    jumps exactly where the solution jumps, so the filter does not blur across two-sided curves."""
    H, W, C = img.shape
    out = np.zeros_like(img); wsum = np.zeros((H, W, 1))
    pad = lambda a: np.pad(a, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    I, G = pad(img), pad(guide)
    M = pad((np.ones((H, W)) if mask is None else mask.astype(float))[..., None])
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ws = np.exp(-(dx * dx + dy * dy) / (2 * sigma_s ** 2))
            sl = (slice(radius + dy, radius + dy + H), slice(radius + dx, radius + dx + W))
            dg = ((G[sl] - guide) ** 2).sum(-1, keepdims=True)
            w = ws * np.exp(-dg / (2 * sigma_r ** 2)) * M[sl]
            out += w * I[sl]; wsum += w
    return out / np.maximum(wsum, 1e-12)


def ring_field(value=300.0, centre=(0.5, 0.5), radius=0.27, width=0.022, res=400):
    """Ring-shaped absorption sigma(x) = value * exp(-(r - radius)^2 / 2 width^2) (a 'decal' that
    stays legible at low resolution, unlike text: see the notebook, Sec. 7)."""
    c = np.asarray(centre, float)

    def sigma(x):
        r = np.linalg.norm(np.asarray(x, float) - c, axis=1)
        return value * np.exp(-0.5 * ((r - radius) / width) ** 2)
    g = (np.arange(res) + 0.5) / res
    X, Y = np.meshgrid(g, g)
    sigma.image = sigma(np.c_[X.ravel(), Y.ravel()]).reshape(res, res) / value
    return sigma
