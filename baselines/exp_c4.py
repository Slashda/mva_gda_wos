"""C4 : navigation sur un potentiel FD. python baselines/exp_c4.py [--plot-only]

Utilise les couloirs et l'intégrateur de C s'ils existent (ADAPTER get_env /
get_integrator) ; sinon un couloir en L local et une montée de gradient
normalisé, pour que le script tourne dès maintenant.
Potentiel : u harmonique, u = 1 sur le disque du but, 0 sur les murs.
"""
import numpy as np

from utils import timer, save_results, load_results, parse_cli, apply_style, save_fig
from problems import Problem, sdf_box, sdf_disk, sdf_union, sdf_minus
from fd import solve_fd, gradient

SEED = 4
WIDTHS = [0.02, 0.04, 0.08]
NS = [32, 64, 128, 256, 512]
N_STARTS = 10
STEP = 2e-3          # longueur d'un pas de l'intégrateur
T_STEPS = 2000
NAME = "c4_navigation"


# ---------------------------------------------------------------- environnement (C ou local)
def corridor_fallback(w):
    """Couloir en L de largeur w dans [0,1]^2 ; but en haut de la branche verticale."""
    x0, x1, yb = 0.1, 0.85, 0.15
    horiz = lambda x: sdf_box(x, ((x0 + x1) / 2, yb), ((x1 - x0) / 2, w / 2))          # noqa: E731
    xv = x1 - w / 2
    vert = lambda x: sdf_box(x, (xv, (yb + 0.85) / 2), (w / 2, (0.85 - yb) / 2))      # noqa: E731
    goal_c, goal_r = np.array([xv, 0.85 - w / 2]), w / 4
    walls = lambda x: sdf_union(horiz(x), vert(x))                                     # noqa: E731
    goal = lambda x: sdf_disk(x, goal_c, goal_r)                                        # noqa: E731

    p = Problem(sdf=lambda x: sdf_minus(walls(x), goal(x)),
                g=lambda x: np.where(np.abs(goal(x)) < np.abs(walls(x)), 1.0, 0.0),
                bbox=(0.0, 1.0, 0.0, 1.0), name=f"corridor_w{w}")
    p.sdf_walls, p.sdf_goal = walls, goal          # pour les figures
    starts = np.stack([np.linspace(x0 + 0.03, x0 + 0.2, N_STARTS),
                       yb + np.linspace(-w / 4, w / 4, N_STARTS)], axis=1)
    return p, starts, goal_c, goal_r


def get_env(w):
    try:
        from wos.navigation import corridor   # ADAPTER : module de C
        return corridor(w)
    except ImportError:
        return corridor_fallback(w)


def integrate_fallback(grad_fn, sdf, x0, goal_c, goal_r):
    """Montée de gradient normalisé, pas fixe. Renvoie un booléen de succès par départ."""
    x = np.array(x0, float)
    alive = np.ones(len(x), bool)
    success = np.zeros(len(x), bool)
    for _ in range(T_STEPS):
        if not alive.any():
            break
        a = np.flatnonzero(alive)
        gr = grad_fn(x[a])
        nrm = np.linalg.norm(gr, axis=1, keepdims=True)
        x[a] += STEP * gr / np.where(nrm > 0, nrm, 1.0)
        reached = np.linalg.norm(x[a] - goal_c, axis=1) <= goal_r + STEP
        crashed = (sdf(x[a]) > 0) & ~reached
        success[a[reached]] = True
        alive[a[reached | crashed]] = False
    return success


def get_integrator():
    try:
        from wos.navigation import integrate   # ADAPTER : intégrateur de C
        return integrate
    except ImportError:
        return integrate_fallback


# ---------------------------------------------------------------- expérience
def run():
    integrate = get_integrator()
    rate = np.zeros((len(WIDTHS), len(NS)))
    times = np.zeros_like(rate)
    for i, w in enumerate(WIDTHS):
        p, starts, gc, gr = get_env(w)
        for j, n in enumerate(NS):
            with timer() as t:
                U, g = solve_fd(p, n)
            ok = integrate(lambda x: gradient(U, g, x), p.sdf, starts, gc, gr)
            rate[i, j], times[i, j] = ok.mean(), t.elapsed
            print(f"w={w:.2f} n={n:>4d}  w/h={w * (n - 1):5.1f}  succès={rate[i, j]:.2f}  t_FD={t.elapsed:.2f}s")
    save_results(NAME, widths=WIDTHS, ns=NS, rate=rate, times=times)


def plot():
    d = load_results(NAME)
    plt = apply_style()
    fig, ax = plt.subplots(figsize=(5, 4))
    for w, r in zip(d["widths"], d["rate"]):
        ax.semilogx(d["ns"], r, "o-", base=2, label=f"largeur {w:g}")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("$n$ (points de grille par axe)")
    ax.set_ylabel("taux de réussite")
    ax.set_title("Navigation sur potentiel FD")
    ax.legend()
    save_fig(fig, "c4_navigation")


if __name__ == "__main__":
    args = parse_cli(__doc__)
    if not args.plot_only:
        run()
    plot()
