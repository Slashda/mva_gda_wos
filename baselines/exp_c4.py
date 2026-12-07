"""C4 : navigation sur un potentiel FD, dans le couloir de N3 (Rayan). python baselines/exp_c4.py [--plot-only]

Même environnement et mêmes règles que navigation/harmonic_nav.py (expérience N3) :
couloir droit make_corridor_problem(width=W, length=0.76), u = 0 sur le disque du but,
u = 1 sur les murs ; le robot descend le gradient normalisé, pas de 0,018, au plus 80 pas,
arrêt « but » si goal_sdf <= 0,012, « collision » si sdf >= -1e-3.
Seul l'estimateur du gradient change : gradient du potentiel FD au lieu du gradient WoS.
FD étant déterministe, on part de 5 points décalés de offset * W autour de l'axe.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils import timer, save_results, load_results, parse_cli, apply_style, save_fig  # noqa: E402
from fd import solve_fd, gradient, evaluate  # noqa: E402
from navigation.harmonic_nav import make_corridor_problem, navigate_robot  # noqa: E402

WIDTHS = [0.36, 0.27, 0.24, 0.16, 0.11, 0.05]   # largeurs de N3, + 0,05 (limite de FD en double précision)
NS = [16, 32, 64, 128, 256]
OFFSETS = np.linspace(-0.3, 0.3, 5)       # départs décalés de offset * W autour de l'axe
BBOX = (0.0, 1.0, 0.0, 1.0)
LENGTH = 0.76
STEP, MAX_STEPS = 0.018, 80               # identiques à N3
GOAL_TOL, WALL_TOL = 0.012, -1e-3         # règles d'arrêt de navigate_robot
WOS_WALKS, WOS_SEED = 256, 1000           # marche WoS de référence (= premier essai de N3)
NAME = "c4_navigation"


def navigate_fd(pb, meta, U, grid, start):
    """Mêmes règles d'arrêt que navigate_robot ; renvoie (statut, nombre de pas)."""
    x = np.array(start, float)
    for k in range(MAX_STEPS):
        if meta["goal_sdf"](x[None])[0] <= GOAL_TOL:
            return "goal", k
        if pb.sdf(x[None])[0] >= WALL_TOL:
            return "collision", k
        gr = gradient(U, grid, x[None])[0]
        nrm = np.linalg.norm(gr)
        if nrm == 0:
            return "zero_gradient", k
        x = x - STEP * gr / nrm          # descente : u = 0 au but
    return "timeout", MAX_STEPS


def run():
    shape = (len(WIDTHS), len(NS))
    rate, t_fd, w_over_h = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    grad_start, u_gap_start, wos_time, wos_status = (np.zeros(len(WIDTHS)), np.zeros(len(WIDTHS)),
                                                     np.zeros(len(WIDTHS)), [])
    for i, W in enumerate(WIDTHS):
        pb, meta = make_corridor_problem(width=W, length=LENGTH)
        starts = meta["start"] + np.outer(OFFSETS * W, [0, 1])
        for j, n in enumerate(NS):
            with timer() as t:
                U, grid = solve_fd(pb, n, bbox=BBOX)
            res = [navigate_fd(pb, meta, U, grid, s) for s in starts]
            ok = [r[0] == "goal" for r in res]
            rate[i, j], t_fd[i, j], w_over_h[i, j] = np.mean(ok), t.elapsed, W / grid["h"]
            fails = sorted({r[0] for r in res if r[0] != "goal"})
            print(f"W={W:.2f} n={n:>4d}  W/h={w_over_h[i, j]:5.2f}  succès={int(sum(ok))}/{len(ok)}"
                  f"  t_FD={t.elapsed:.3f}s" + (f"  échecs : {', '.join(fails)}" if fails else ""))
        # |grad u| et 1 - u au départ, sur la grille la plus fine (U de la dernière itération)
        s0 = meta["start"][None]
        grad_start[i] = np.linalg.norm(gradient(U, grid, s0)[0])
        u_gap_start[i] = 1.0 - evaluate(U, grid, s0)[0]
        print(f"   n={NS[-1]} : |grad u|(départ) = {grad_start[i]:.2e},  1 - u(départ) = {u_gap_start[i]:.2e}")
        # référence : une navigation WoS de N3 (même graine que le premier essai de N3)
        r = navigate_robot(pb, meta["start"], meta["goal_sdf"], step_size=STEP, n_walks=WOS_WALKS,
                           max_nav_steps=MAX_STEPS, seed=WOS_SEED)
        wos_time[i] = r["time_s"]
        wos_status.append(r["status"])
        print(f"   WoS (N={WOS_WALKS}, graine {WOS_SEED}) : statut={r['status']}, {r['steps']} pas, "
              f"t={r['time_s']:.2f}s ({r['time_s'] / max(r['steps'], 1) * 1e3:.0f} ms par pas)")
    save_results(NAME, widths=WIDTHS, ns=NS, offsets=OFFSETS, rate=rate, t_fd=t_fd, w_over_h=w_over_h,
                 grad_start=grad_start, u_gap_start=u_gap_start, wos_time=wos_time,
                 wos_status=np.array(wos_status))


def plot():
    d = load_results(NAME)
    plt = apply_style()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.markersize": 3.5})
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    for W, r in zip(d["widths"], d["rate"]):
        ax.semilogx(d["ns"], 100 * r, "o-", base=2, label=f"$W = {W:g}$")
    ax.set_ylim(-5, 105)
    ax.set_xlabel("grid points per axis $n$")
    ax.set_ylabel("FD success rate (%)")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, "c4_navigation")


if __name__ == "__main__":
    args = parse_cli(__doc__)
    if not args.plot_only:
        run()
    plot()
