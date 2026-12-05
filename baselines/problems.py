"""Problèmes jouets de la piste A, au format Problem.

Équation : div(alpha grad u) - sigma u = -f dans Omega, u = g sur le bord.
Convention SDF : négative dedans, nulle sur le bord, positive dehors.
Tous les champs sont vectorisés : x de forme (M, 2).
"""
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

import utils  # noqa: F401  (ajoute la racine au sys.path pour wos.core)
from utils import closest_point


# ---------------------------------------------------------------- Problem
def _zeros(x):
    return np.zeros(len(x))


def _ones(x):
    return np.ones(len(x))


def _zeros2(x):
    return np.zeros((len(x), 2))


try:  # Problem de B = wos.core.Problem + bbox, name (champs None = valeurs par défaut)
    from wos.core_ext import Problem
except ImportError:
    @dataclass
    class Problem:
        sdf: Callable
        g: Callable
        f: Callable = _zeros
        alpha: Callable = _ones
        grad_alpha: Callable = _zeros2
        lap_alpha: Callable = _zeros
        sigma: Callable = _zeros
        exact: Optional[Callable] = None
        bbox: tuple = (0.0, 1.0, 0.0, 1.0)   # boîte englobante (xmin, xmax, ymin, ymax)
        name: str = ""


# ---------------------------------------------------------------- briques SDF
def sdf_disk(x, c, r):
    return np.linalg.norm(np.asarray(x) - np.asarray(c, float), axis=1) - r


def sdf_box(x, c, half):
    q = np.abs(np.asarray(x) - np.asarray(c, float)) - np.asarray(half, float)
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(np.maximum(q[:, 0], q[:, 1]), 0.0)
    return outside + inside


def sdf_union(a, b):
    return np.minimum(a, b)


def sdf_minus(a, b):
    """La forme a privée de b."""
    return np.maximum(a, -b)


# ---------------------------------------------------------------- plaque
def plate_exact(x, kmax=199):
    """Série de Fourier de la plaque [0,1]^2 chauffée à 100 sur le côté x = 0."""
    x = np.asarray(x, float)
    X, Y = x[:, 0:1], x[:, 1:2]
    k = np.arange(1, kmax + 1, 2, dtype=float)[None, :]
    kp = k * np.pi
    # sinh(kπ(1-x))/sinh(kπ) réécrit sans dépassement de capacité
    ratio = np.exp(-kp * X) * (1 - np.exp(-2 * kp * (1 - X))) / (1 - np.exp(-2 * kp))
    return np.sum(400.0 / kp * np.sin(kp * Y) * ratio, axis=1)


def plate():
    def sdf(x):
        return sdf_box(x, (0.5, 0.5), (0.5, 0.5))

    def g(x):
        # tolérance 1e-6 (et non 1e-9) : les points projetés numériquement
        # tombent à ~1e-10 du bord.
        return np.where(np.asarray(x)[:, 0] < 1e-6, 100.0, 0.0)

    return Problem(sdf=sdf, g=g, exact=plate_exact, bbox=(0.0, 1.0, 0.0, 1.0), name="plate")


# ---------------------------------------------------------------- disques
def heated_disk():
    return Problem(
        sdf=lambda x: sdf_disk(x, (0.0, 0.0), 1.0),
        g=_zeros,
        f=_ones,
        exact=lambda x: (1 - np.sum(np.asarray(x) ** 2, axis=1)) / 4,
        bbox=(-1.0, 1.0, -1.0, 1.0),
        name="heated_disk",
    )


def harmonic_disk():
    u = lambda x: np.asarray(x)[:, 0] ** 2 - np.asarray(x)[:, 1] ** 2  # noqa: E731
    return Problem(
        sdf=lambda x: sdf_disk(x, (0.0, 0.0), 1.0),
        g=u,
        exact=u,
        bbox=(-1.0, 1.0, -1.0, 1.0),
        name="harmonic_disk",
    )


# ---------------------------------------------------------------- peigne
def comb(w=0.02, n_teeth=4, height=0.5):
    """Carré [0,1]^2 privé de n_teeth dents verticales de largeur w, partant du bas.

    Les dents dépassent sous y = 0 (jusqu'à -0,1) pour éviter un contact
    tangent avec le bord du carré. g = 1 sur les dents, 0 ailleurs.
    """
    centers = (np.arange(n_teeth) + 1) / (n_teeth + 1)
    y0 = -0.1
    cy, hy = (y0 + height) / 2, (height - y0) / 2

    def sdf_square(x):
        return sdf_box(x, (0.5, 0.5), (0.5, 0.5))

    def sdf_teeth(x):
        d = np.full(len(x), np.inf)
        for cx in centers:
            d = sdf_union(d, sdf_box(x, (cx, cy), (w / 2, hy)))
        return d

    def sdf(x):
        return sdf_minus(sdf_square(x), sdf_teeth(x))

    def g(x):
        return np.where(np.abs(sdf_teeth(x)) < np.abs(sdf_square(x)), 1.0, 0.0)

    p = Problem(sdf=sdf, g=g, bbox=(0.0, 1.0, 0.0, 1.0), name=f"comb_w{w}_n{n_teeth}")
    p.sdf_square, p.sdf_teeth, p.teeth_centers = sdf_square, sdf_teeth, centers
    return p


# ---------------------------------------------------------------- stratifié (provisoire)
def stratified_fallback(A=0.5, k=2):
    """Remplaçant local de stratified(A, k) de B, en attendant son module.

    alpha(x) = 1 + A sin(2π k x1) sur [0,1]^2, sigma = f = 0.
    Solution exacte 1D : u(x1) = F(x1)/F(1), F(x) = ∫_0^x dt/alpha(t),
    calculée par quadrature fine. g = u sur le bord.
    """
    t = np.linspace(0.0, 1.0, 200_001)
    inv = 1.0 / (1 + A * np.sin(2 * np.pi * k * t))
    F = np.concatenate([[0.0], np.cumsum((inv[1:] + inv[:-1]) / 2 * np.diff(t))])
    F /= F[-1]

    def u(x):
        return np.interp(np.clip(np.asarray(x)[:, 0], 0, 1), t, F)

    w = 2 * np.pi * k
    return Problem(
        sdf=lambda x: sdf_box(x, (0.5, 0.5), (0.5, 0.5)),
        g=u,
        alpha=lambda x: 1 + A * np.sin(w * np.asarray(x)[:, 0]),
        grad_alpha=lambda x: np.stack([A * w * np.cos(w * np.asarray(x)[:, 0]), np.zeros(len(x))], axis=1),
        lap_alpha=lambda x: -A * w ** 2 * np.sin(w * np.asarray(x)[:, 0]),
        exact=u,
        bbox=(0.0, 1.0, 0.0, 1.0),
        name=f"stratified_A{A}_k{k}",
    )


def get_stratified(A=0.5, k=2):
    """stratified de B s'il existe, sinon le remplaçant local. ADAPTER le nom du module."""
    try:
        from wos.problems import stratified
        return stratified(A, k)
    except ImportError:
        return stratified_fallback(A, k)


# ---------------------------------------------------------------- contrôle visuel
if __name__ == "__main__":
    print("plaque, centre :", plate_exact(np.array([[0.5, 0.5]]))[0], "(attendu 25)")
    from utils import apply_style, save_fig
    plt = apply_style()
    xs = np.linspace(-0.1, 1.1, 300)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel()], axis=1)
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (name, d) in zip(axs, [
        ("disque", sdf_disk(P, (0.5, 0.5), 0.3)),
        ("boîte", sdf_box(P, (0.5, 0.5), (0.4, 0.2))),
        ("peigne", comb(0.05, 3).sdf(P)),
    ]):
        D = d.reshape(X.shape)
        ax.contour(X, Y, D, levels=15, linewidths=0.5)
        ax.contour(X, Y, D, levels=[0], colors="k", linewidths=2)
        ax.set_title(name)
        ax.set_aspect("equal")
    save_fig(fig, "check_sdf")
    cp = closest_point(plate().sdf, np.array([[1e-3, 0.3], [0.5, 1.2]]))
    print("projections :", cp)
