"""C1 : erreur contre temps sur le matériau stratifié. python baselines/exp_c1.py [--plot-only]

Utilise stratified(A, k) et le WoS à alpha variable de B s'ils existent
(voir problems.get_stratified et utils.get_wos_solver(variable_alpha=True)) ;
sinon le problème de remplacement local, et la courbe WoS est omise.
"""
import numpy as np

from utils import timer, rmse, save_results, load_results, parse_cli, apply_style, save_fig, get_wos_solver
from problems import get_stratified
from fd import solve_fd, evaluate
from em_walk import solve_em

SEED = 1
A, K = 0.5, 2
M = 50
NS_WOS = [10, 32, 100, 316, 1000, 3162, 10000]
EPS_WOS = 1e-4
NS_FD = [16, 32, 64, 128, 256, 512, 1024]
EM_PAIRS = [(1e-2, 100), (3e-3, 300), (1e-3, 1000), (3e-4, 3000), (1e-4, 10000)]   # (h, N)
TARGET = 5e-3                      # erreur visée pour la figure 2
MS = np.unique(np.round(np.logspace(0, 5, 26)).astype(int))
NAME = "c1_error_time"


def run():
    rng = np.random.default_rng(SEED)
    p = get_stratified(A, K)
    pts = rng.uniform(0.05, 0.95, size=(M, 2))
    ref = p.exact(pts)
    res = {}

    rows = []
    for n in NS_FD:
        with timer() as t:
            U, g = solve_fd(p, n)
            u = evaluate(U, g, pts)
        rows.append([n, rmse(u, ref), t.elapsed])
        print(f"FD  n={n:>5d}  RMSE={rows[-1][1]:.2e}  t={t.elapsed:.2f}s")
    res["fd"] = np.array(rows)

    rows = []
    for h, N in EM_PAIRS:
        with timer() as t:
            r = solve_em(p, pts, N, h, rng)
        rows.append([h, N, rmse(r["mean"], ref), t.elapsed])
        print(f"EM  h={h:.0e} N={N:>6d}  RMSE={rows[-1][2]:.2e}  t={t.elapsed:.2f}s  tronquées={r['n_truncated']}")
    res["em"] = np.array(rows)

    solve_wos = get_wos_solver(variable_alpha=True)
    if solve_wos is None:
        print("WoS à alpha variable (B) introuvable : courbe WoS omise.")
        res["wos"] = np.zeros((0, 3))
    else:
        rows = []
        for N in NS_WOS:
            with timer() as t:
                r = solve_wos(p, pts, N, EPS_WOS, rng)
            rows.append([N, rmse(r["mean"], ref), t.elapsed])
            print(f"WoS N={N:>6d}  RMSE={rows[-1][1]:.2e}  t={t.elapsed:.2f}s")
        res["wos"] = np.array(rows)

    save_results(NAME, points=pts, ref=ref, M=M, problem=p.name, **res)


def _time_to_target(err, time, target):
    """Temps (interpolé en log-log) pour atteindre l'erreur target ; NaN si jamais atteinte."""
    order = np.argsort(time)
    err, time = np.asarray(err)[order], np.asarray(time)[order]
    ok = np.flatnonzero(err <= target)
    if len(ok) == 0:
        return np.nan
    i = ok[0]
    if i == 0:
        return time[0]
    le, lt = np.log(err[i - 1:i + 1]), np.log(time[i - 1:i + 1])
    return float(np.exp(lt[0] + (np.log(target) - le[0]) * (lt[1] - lt[0]) / (le[1] - le[0])))


def plot():
    d = load_results(NAME)
    plt = apply_style()
    M0 = int(d["M"])
    curves = {"FD": (d["fd"][:, 1], d["fd"][:, 2], False),
              "Euler-Maruyama": (d["em"][:, 2], d["em"][:, 3], True)}
    if len(d["wos"]):
        curves["WoS"] = (d["wos"][:, 1], d["wos"][:, 2], True)

    fig, ax = plt.subplots(figsize=(5, 4))
    for label, (err, t, _) in curves.items():
        ax.loglog(t, err, "o-", label=label)
    ax.axhline(TARGET, ls=":", color="gray", lw=1)
    ax.set_xlabel("temps (s)")
    ax.set_ylabel(f"RMSE ({M0} points)")
    ax.set_title(f"Stratifié : erreur contre temps")
    ax.legend()
    save_fig(fig, "c1_error_time")

    fig, ax = plt.subplots(figsize=(5, 4))
    for label, (err, t, per_point) in curves.items():
        tt = _time_to_target(err, t, TARGET)
        if np.isnan(tt):
            print(f"{label} n'atteint pas l'erreur {TARGET:g} : omis de la figure 2.")
            continue
        # FD : coût indépendant de M ; méthodes ponctuelles : coût par point x M.
        ax.loglog(MS, np.full(len(MS), tt) if not per_point else tt / M0 * MS, label=label)
    ax.set_xlabel("nombre $M$ de points voulus")
    ax.set_ylabel(f"temps pour RMSE ≤ {TARGET:g} (s)")
    ax.set_title("Coût en fonction du nombre de points")
    ax.legend()
    save_fig(fig, "c1_time_vs_M")


if __name__ == "__main__":
    args = parse_cli(__doc__)
    if not args.plot_only:
        run()
    plot()
