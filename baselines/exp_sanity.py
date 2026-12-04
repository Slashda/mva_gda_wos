"""Sanity check : WoS (et FD) sur la plaque chauffée. python baselines/exp_sanity.py [--plot-only]"""
import numpy as np

from utils import timer, rmse, save_results, load_results, parse_cli, apply_style, save_fig, get_wos_solver
from problems import plate
from fd import solve_fd, evaluate

SEED = 0
EPS = 1e-4
NS_WOS = np.unique(np.round(10 ** np.arange(1, 5.01, 0.5)).astype(int))   # 10 ... 1e5, pas √10
NS_FD = [17, 33, 65, 129, 257]
N_POINTS = 20
NAME = "sanity"


def run():
    rng = np.random.default_rng(SEED)
    p = plate()
    pts = np.vstack([[0.5, 0.5], rng.uniform(0.2, 0.8, size=(N_POINTS, 2))])
    ref = p.exact(pts)
    solve_wos = get_wos_solver()

    wos_rmse, wos_time, wos_center = [], [], []
    for N in NS_WOS:
        with timer() as t:
            r = solve_wos(p, pts, N, EPS, rng)
        wos_rmse.append(rmse(r["mean"], ref)); wos_time.append(t.elapsed); wos_center.append(r["mean"][0])
        print(f"WoS N={N:>6d}  RMSE={wos_rmse[-1]:.4f}  centre={r['mean'][0]:.3f}  t={t.elapsed:.2f}s")

    fd_rmse, fd_time = [], []
    for n in NS_FD:
        with timer() as t:
            U, g = solve_fd(p, n)
        fd_rmse.append(rmse(evaluate(U, g, pts), ref)); fd_time.append(t.elapsed)
        print(f"FD  n={n:>4d}  RMSE={fd_rmse[-1]:.2e}  t={t.elapsed:.3f}s")

    save_results(NAME, points=pts, ref=ref, Ns=NS_WOS, wos_rmse=wos_rmse, wos_time=wos_time,
                 wos_center=wos_center, ns_fd=NS_FD, fd_rmse=fd_rmse, fd_time=fd_time, eps=EPS)


def plot():
    d = load_results(NAME)
    plt = apply_style()
    fig, ax = plt.subplots(figsize=(5, 4))
    Ns = d["Ns"]
    ax.loglog(Ns, d["wos_rmse"], "o-", label=f"WoS, ε = {float(d['eps']):.0e}")
    c = d["wos_rmse"][0] * np.sqrt(Ns[0])
    ax.loglog(Ns, c / np.sqrt(Ns), "k--", lw=1, label=r"pente $-1/2$")
    for n, e in zip(d["ns_fd"], d["fd_rmse"]):
        if n in (17, 65, 257):
            ax.axhline(e, ls=":", lw=1, color="gray")
            ax.text(Ns[0], e, f" FD n={n}", va="bottom", fontsize=8, color="gray")
    ax.set_xlabel("nombre de marches $N$")
    ax.set_ylabel("RMSE (21 points)")
    ax.set_title("Plaque chauffée : WoS contre Fourier")
    ax.legend()
    save_fig(fig, "sanity_plate")


if __name__ == "__main__":
    args = parse_cli(__doc__)
    if not args.plot_only:
        run()
    plot()
