"""Matplotlib helpers shared by the group (style, fields, walks, convergence plots).

Colour rules (so that all figures of the report look alike):
* categorical series -> SERIES colours, always in this order (never cycled);
* magnitudes (solution u, cost) -> sequential single-hue map ``SEQ``;
* signed quantities (error, sigma', weights - 1) -> diverging map ``DIV`` centred on 0.
If C ships ``style.mplstyle`` at the root, :func:`use_style` loads it on top.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
SEQ = LinearSegmentedColormap.from_list("wos_seq", ["#f3f8fe", "#a9cdf5", "#257de0", "#0b3d78", "#061f3d"])
DIV = LinearSegmentedColormap.from_list("wos_div", ["#0b3d78", "#257de0", "#f2f2f2", "#f47230", "#7a2c06"])

ROOT = Path(__file__).resolve().parents[1]


def use_style():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "lines.linewidth": 2.0, "lines.markersize": 5,
        "legend.frameon": False, "image.cmap": "wos_seq",
    })
    try:
        mpl.colormaps.register(SEQ)
        mpl.colormaps.register(DIV)
    except ValueError:
        pass
    style = ROOT / "style.mplstyle"
    if style.exists():
        plt.style.use(str(style))


def savefig(fig, name, folder="figures/B"):
    out = ROOT / folder
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    return out / f"{name}.png"


# ----------------------------------------------------------------------------- fields
def plot_field(ax, X, Y, Z, mask=None, cmap=None, diverging=False, vmin=None, vmax=None,
               colorbar=True, label=None, sdf=None):
    Z = np.array(Z, float).reshape(X.shape)
    if mask is not None:
        Z = np.where(np.asarray(mask).reshape(X.shape), Z, np.nan)
    norm = None
    if diverging:
        m = np.nanmax(np.abs(Z)) if vmax is None else vmax
        norm = TwoSlopeNorm(0.0, -m, m)
        cmap = cmap or DIV
        vmin = vmax = None
    im = ax.pcolormesh(X, Y, Z, cmap=cmap or SEQ, norm=norm, vmin=vmin, vmax=vmax, shading="auto",
                       rasterized=True)
    if sdf is not None:
        P = np.stack([X.ravel(), Y.ravel()], 1)
        ax.contour(X, Y, sdf(P).reshape(X.shape), levels=[0], colors=INK, linewidths=1.0)
    ax.set_aspect("equal")
    ax.grid(False)
    if colorbar:
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        if label:
            cb.set_label(label)
    return im


def draw_walk(ax, centres, radii, color=SERIES[0], circles=True, max_circles=60, lw=1.0, label=None):
    """Draw a WoS walk: path + (some) empty balls."""
    ax.plot(centres[:, 0], centres[:, 1], "-", color=color, lw=lw, label=label)
    ax.plot(centres[0, 0], centres[0, 1], "o", color=color, ms=7, mec="white", mew=1.5, zorder=5)
    ax.plot(centres[-1, 0], centres[-1, 1], "s", color=color, ms=6, mec="white", mew=1.2, zorder=5)
    if circles:
        for c, r in list(zip(centres, radii))[:max_circles]:
            ax.add_patch(plt.Circle(c, r, fill=False, color=color, alpha=0.35, lw=0.8))


# ----------------------------------------------------------------------------- convergence plots
def fit_loglog(x, y):
    """Least-squares slope and prefactor of log y = p log x + log C."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = (x > 0) & (y > 0) & np.isfinite(y)
    p, logc = np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)
    return p, np.exp(logc)


def ref_slope(ax, x, y_anchor, slope, label=None, color=INK2, ls="--"):
    """Reference line y = y_anchor * (x / x[0])^slope."""
    x = np.asarray(x, float)
    ax.plot(x, y_anchor * (x / x[0]) ** slope, ls, color=color, lw=1.2, label=label)
