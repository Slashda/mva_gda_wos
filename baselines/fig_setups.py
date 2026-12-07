"""Figure des problèmes test (2 x 2, une colonne) : python baselines/fig_setups.py -> figures/A/setups.pdf

(a) C1 : disque, alpha variable, 50 points de requête (mêmes points que exp_c1).
(b) C2 : peigne (4 dents, w = 0,02), nœuds de la grille FD n = 17, ligne y = 0,55.
(c) C3 : disque chauffé, point (0,8 ; 0), une marche WoS.
(d) C4 : couloir droit de N3 (W = 0,11), but, 5 départs, nœuds de la grille n = 16.
"""
import numpy as np

from utils import apply_style, save_fig
from problems import comb, heated_disk
import exp_c1
import exp_c2
import exp_c4

HOT, COLD, PTS, WOS, GRID = "#d62728", "0.25", "k", "#1f77b4", "0.55"
GRID_IN = "#9467bd"              # nœuds FD intérieurs (violet), panneau (d)
X0_B = (0.8, 0.0)                # départ de la marche (b) = point de requête de C3
FILL_SOURCE = "#fde5cc"          # orange très clair
NFINE = 400
WALK_EPS = 1e-2                  # epsilon de la marche dessinée (lisibilité)
LW = 0.8


def _field(fn, bbox, n=NFINE):
    xs = np.linspace(bbox[0], bbox[1], n)
    ys = np.linspace(bbox[2], bbox[3], n)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return X, Y, fn(np.stack([X.ravel(), Y.ravel()], 1)).reshape(n, n)


def _setup(ax, letter, lims):
    ax.set_aspect("equal")
    ax.set_xlim(lims[0], lims[1]); ax.set_ylim(lims[2], lims[3])
    ax.axis("off")
    ax.text(0.0, 1.0, f"({letter})", transform=ax.transAxes, fontweight="bold", fontsize=8,
            va="top", ha="left", zorder=10, bbox=dict(fc="white", ec="none", pad=0.6))


def _grid_nodes(ax, n, bbox=(0, 1, 0, 1), sdf=None):
    """Nœuds de la grille FD en gris ; si sdf est donnée, les nœuds intérieurs (sdf < 0) en GRID_IN."""
    xs = np.linspace(bbox[0], bbox[1], n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel()], 1)
    inside = np.zeros(len(P), bool) if sdf is None else sdf(P) < 0
    ax.scatter(*P[~inside].T, s=0.6, color=GRID, linewidths=0, zorder=3)
    if inside.any():
        ax.scatter(*P[inside].T, s=2.0, color=GRID_IN, linewidths=0, zorder=4)
    return xs, int(inside.sum())


# ---------------------------------------------------------------- panneaux
def panel_a(ax):
    p = exp_c1.make_problem("manufactured_disk")
    pts = exp_c1.make_points("manufactured_disk", np.random.default_rng(exp_c1.SEED))   # = points de C1
    X, Y, D = _field(p.sdf, (0, 1, 0, 1))
    _, _, A = _field(p.alpha, (0, 1, 0, 1))
    ax.pcolormesh(X, Y, np.ma.masked_where(D > 0, A), cmap="Greens", vmin=0.3, vmax=1.6,
                  shading="auto", rasterized=True)
    ax.contour(X, Y, D, levels=[0], colors=COLD, linewidths=LW)
    ax.scatter(pts[:, 0], pts[:, 1], s=1.5, color=PTS, linewidths=0, zorder=4)
    _setup(ax, "a", (-0.02, 1.02, -0.02, 1.02))


def _wos_walk(sdf, x0, seed, eps=WALK_EPS, max_steps=50):
    rng = np.random.default_rng(seed)
    x, path, radii = np.array(x0, float), [np.array(x0, float)], []
    for _ in range(max_steps):
        r = -sdf(x[None])[0]
        if r < eps:
            break
        radii.append(r)
        th = rng.uniform(0, 2 * np.pi)
        x = x + r * np.array([np.cos(th), np.sin(th)])
        path.append(x)
    return np.array(path), np.array(radii)


def _readable_seed(sdf, x0, n_lo=4, n_hi=5):
    """Première graine dont la marche a 4 ou 5 cercles et dont les cercles ne sont pas minuscules."""
    for seed in range(1000):
        path, radii = _wos_walk(sdf, x0, seed)
        if n_lo <= len(radii) <= n_hi and radii[-1] > 0.03 and np.ptp(path[:, 0]) + np.ptp(path[:, 1]) > 0.8:
            return seed
    return 0


def panel_b(ax, seed=None, letter="c"):
    p = heated_disk()
    x0 = np.array(X0_B)
    X, Y, D = _field(p.sdf, (-1, 1, -1, 1))
    ax.contourf(X, Y, D, levels=[-10, 0], colors=[FILL_SOURCE])
    ax.contour(X, Y, D, levels=[0], colors=COLD, linewidths=LW)
    seed = _readable_seed(p.sdf, x0) if seed is None else seed
    path, radii = _wos_walk(p.sdf, x0, seed)
    for c, r in zip(path[:-1], radii):
        ax.add_patch(__import__("matplotlib.patches", fromlist=["Circle"]).Circle(
            c, r, fill=False, ec=WOS, lw=0.5, zorder=3))
    ax.plot(path[:, 0], path[:, 1], "-", color=WOS, lw=0.5, zorder=4)
    ax.scatter(path[1:, 0], path[1:, 1], s=1.5, color=WOS, linewidths=0, zorder=4)
    ax.scatter([x0[0]], [x0[1]], marker="*", s=30, color=PTS, linewidths=0, zorder=5)
    _setup(ax, letter, (-1.04, 1.04, -1.04, 1.04))
    return seed, len(radii)


def panel_c(ax, letter="b"):
    p = comb(exp_c2.W, exp_c2.N_TEETH)
    X, Y, _ = _field(p.sdf, (-0.05, 1.05, -0.05, 1.05))   # déborde du carré : contour 0 bien défini
    P = np.stack([X.ravel(), Y.ravel()], 1)
    sq = p.sdf_square(P).reshape(X.shape)
    teeth = p.sdf_teeth(P).reshape(X.shape)
    ax.contour(X, Y, sq, levels=[0], colors=COLD, linewidths=LW)
    ax.contourf(X, Y, np.where(sq <= 0, teeth, 1.0), levels=[-10, 0], colors=[HOT], zorder=2)
    xs, _ = _grid_nodes(ax, 17)
    ax.plot([0, 1], [exp_c2.Y_LINE] * 2, ls=(0, (2, 2)), color="k", lw=0.5, zorder=4)
    _setup(ax, letter, (-0.06, 1.02, -0.02, 1.10))
    # vérification : aucun nœud de la grille n = 17 dans une dent
    Xn, Yn = np.meshgrid(xs, xs, indexing="ij")
    inside = p.sdf_teeth(np.stack([Xn.ravel(), Yn.ravel()], 1)) < 0
    return int(inside.sum())


def panel_d(ax, w=0.11, n=16):
    """Couloir droit de N3 (Rayan), largeur w, avec les 5 départs de exp_c4 et la grille FD n.
    Avec w = 0,11 et n = 16 (W/h = 1,65), FD échoue : gradient nul au départ."""
    pb, meta = exp_c4.make_corridor_problem(width=w, length=exp_c4.LENGTH)
    starts = meta["start"] + np.outer(exp_c4.OFFSETS * w, [0, 1])
    X, Y, D = _field(pb.sdf, (0, 1, 0, 1), n=800)
    _, _, G = _field(meta["goal_sdf"], (0, 1, 0, 1), n=800)
    ax.contour(X, Y, D, levels=[0], colors=COLD, linewidths=LW)                 # murs
    ax.contourf(X, Y, G, levels=[-10, 0], colors=[HOT], zorder=2)               # but
    xs, n_inside = _grid_nodes(ax, n, sdf=pb.sdf)
    ax.scatter(starts[:, 0], starts[:, 1], s=1.5, color=PTS, linewidths=0, zorder=5)
    x0, x1 = meta["x_bounds"]
    _setup(ax, "d", (x0 - 0.03, x1 + 0.03, 0.5 - 0.42, 0.5 + 0.42))
    return int(np.sum(np.abs(xs - 0.5) < w / 2)), n_inside


def main():
    plt = apply_style()
    fig, axs = plt.subplots(2, 2, figsize=(3.3, 3.3))
    panel_a(axs[0, 0])
    n_in_teeth = panel_c(axs[0, 1], letter="b")   # (b) C2 : peigne
    seed, nsteps = panel_b(axs[1, 0], letter="c")  # (c) C3 : disque chauffé
    n_across, n_inside = panel_d(axs[1, 1])
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99, wspace=0.06, hspace=0.06)
    save_fig(fig, "setups")
    print(f"(b) nœuds n=17 dans une dent : {n_in_teeth} ; (c) graine {seed}, {nsteps} cercles ; "
          f"(d) rangées de nœuds dans la largeur du couloir : {n_across}, nœuds intérieurs : {n_inside}")


if __name__ == "__main__":
    main()
