"""C1 : erreur contre temps, FD vs Euler-Maruyama vs WoS (delta tracking de B), alpha variable.

Deux problèmes :
  * stratified    : stratified(A=0,5, k=2) de B sur le carré (FD favorisé : bord droit, u lisse) ;
  * manufactured_disk : manufactured_variable de B (alpha, f variables, solution fabriquée) posé
    sur le disque de centre (0,5 ; 0,5) et de rayon 0,5 : bord courbe -> escalier pour FD.
    La solution fabriquée est définie dans tout le plan : seule la SDF change.

python baselines/exp_c1.py [--plot-only] [--problem stratified|manufactured_disk]
Sorties : results/c1_<pb>.npz, results/c1_<pb>_table.md, figures/A/c1_<pb>_error_time.pdf,
figures/A/c1_<pb>_time_vs_M.pdf.
"""
import argparse
import dataclasses

import numpy as np

from utils import (timer, rmse, save_results, load_results, apply_style, save_fig,
                   get_wos_solver, RESULTS_DIR)
from problems import get_stratified, sdf_disk
from fd import solve_fd, evaluate
from em_walk import solve_em

SEED = 1
M = 50
NS_WOS = [10, 32, 100, 316, 1000, 3162, 10000, 31623, 100000]
EPS_WOS = 1e-4
NS_FD = [16, 32, 64, 128, 256, 512, 1024]
EM_PAIRS = [(1e-2, 100), (3e-3, 300), (1e-3, 1000), (3e-4, 3000), (1e-4, 10000)]   # (h, N)
TARGET = 1e-2                      # erreur visée pour la figure 2
TARGETS_TABLE = [1e-2, 5e-3]       # M* donné dans le tableau pour ces cibles
MS = np.logspace(0, 5, 200)
PROBLEMS = ["stratified", "manufactured_disk"]
LABELS = {"fd": "FD", "em": "Euler–Maruyama", "wos": "WoS (delta tracking)"}
COLORS = {"fd": "C0", "em": "C1", "wos": "C2"}


# ---------------------------------------------------------------- problèmes et points
def make_problem(name):
    if name == "stratified":
        return get_stratified(0.5, 2)
    if name == "manufactured_disk":
        from repro.problems import manufactured_variable
        p = manufactured_variable(beta=0.5, sigma0=0.0, k=1)
        # meta vidé : les bornes de sigma' (donc sigma_bar) sont recalculées sur le disque
        return dataclasses.replace(p, sdf=lambda x: sdf_disk(x, (0.5, 0.5), 0.5),
                                   bbox=(0.0, 1.0, 0.0, 1.0), name="manufactured_disk", meta={})
    raise ValueError(name)


def make_points(name, rng):
    if name == "stratified":
        return rng.uniform(0.05, 0.95, size=(M, 2))
    r = 0.45 * np.sqrt(rng.uniform(0, 1, M))            # uniformes dans le disque de rayon 0,45
    th = rng.uniform(0, 2 * np.pi, M)
    return np.stack([0.5 + r * np.cos(th), 0.5 + r * np.sin(th)], axis=1)


# ---------------------------------------------------------------- calcul
def run(name):
    rng = np.random.default_rng(SEED)
    p = make_problem(name)
    pts = make_points(name, rng)
    ref = p.exact(pts)
    res = {}

    rows = []
    for n in NS_FD:
        # FD est déterministe : les résolutions rapides (< 0,1 s) sont chronométrées 5 fois, on garde
        # le minimum, sinon le bruit du chronomètre domine aux petites grilles.
        best = np.inf
        for rep in range(5):
            with timer() as t:
                U, g = solve_fd(p, n)
                u = evaluate(U, g, pts)
            best = min(best, t.elapsed)
            if t.elapsed > 0.1:
                break
        rows.append([n, rmse(u, ref), best])
        print(f"FD  n={n:>5d}  RMSE={rows[-1][1]:.2e}  t={best:.4f}s")
    res["fd"] = np.array(rows)                      # n, rmse, temps

    rows = []
    for h, N in EM_PAIRS:
        with timer() as t:
            r = solve_em(p, pts, N, h, rng)
        rows.append([h, N, rmse(r["mean"], ref), t.elapsed, r["mean_steps"].mean(), r["n_truncated"],
                     np.sqrt(np.mean(r["std"] ** 2))])
        print(f"EM  h={h:.0e} N={N:>6d}  RMSE={rows[-1][2]:.2e}  t={t.elapsed:.2f}s  "
              f"pas={rows[-1][4]:.0f}  tronquées={r['n_truncated']}")
    res["em"] = np.array(rows)                      # h, N, rmse, temps, pas moyens, tronquées, écart-type par marche (RMS sur les points)

    solve_wos = get_wos_solver(variable_alpha=True)
    rows = []
    if solve_wos is None:
        print("WoS à alpha variable (B) introuvable : courbe WoS omise.")
    else:
        for N in NS_WOS:
            with timer() as t:
                r = solve_wos(p, pts, N, EPS_WOS, rng)
            rows.append([N, rmse(r["mean"], ref), t.elapsed, r["mean_steps"].mean(), r["sigma_bar"],
                         np.sqrt(np.mean(r["std"] ** 2))])
            print(f"WoS N={N:>6d}  RMSE={rows[-1][1]:.2e}  t={t.elapsed:.2f}s  "
                  f"pas={rows[-1][3]:.1f}  sigma_bar={r['sigma_bar']:.1f}")
    res["wos"] = np.array(rows).reshape(-1, 6)      # N, rmse, temps, pas moyens, sigma_bar, écart-type par marche

    save_results(f"c1_{name}", points=pts, ref=ref, M=M, eps_wos=EPS_WOS, **res)


# ---------------------------------------------------------------- analyse
def _time_to_target(err, time, target):
    """Temps (interpolé en log-log) pour atteindre l'erreur target ; NaN si jamais atteinte."""
    order = np.argsort(time)
    err, time = np.asarray(err)[order], np.asarray(time)[order]
    ok = np.flatnonzero(err <= target)
    if len(ok) == 0:
        return np.nan
    i = ok[0]
    if i == 0:
        return float(time[0])
    le, lt = np.log(err[i - 1:i + 1]), np.log(time[i - 1:i + 1])
    return float(np.exp(lt[0] + (np.log(target) - le[0]) * (lt[1] - lt[0]) / (le[1] - le[0])))


def _curves(d):
    """label -> (rmse, temps, coût proportionnel à M ?)"""
    c = {"fd": (d["fd"][:, 1], d["fd"][:, 2], False),
         "em": (d["em"][:, 2], d["em"][:, 3], True)}
    if len(d["wos"]):
        c["wos"] = (d["wos"][:, 1], d["wos"][:, 2], True)
    return c


def crossover(d, target):
    """M* tel que t_FD = (t_méthode / M0) * M*, pour chaque méthode ponctuelle. NaN si pas de croisement."""
    M0 = int(d["M"])
    c = _curves(d)
    t_fd = _time_to_target(*c["fd"][:2], target)
    out = {}
    for k in ("em", "wos"):
        if k in c:
            t = _time_to_target(*c[k][:2], target)
            out[k] = t_fd / (t / M0) if np.isfinite(t) and np.isfinite(t_fd) else np.nan
    return t_fd, out


def write_table(name):
    """Tableau markdown : résultats, écart-type par marche, temps par pas, rapport de variances, M*."""
    d = load_results(f"c1_{name}")
    M0 = int(d["M"])
    us = lambda t, N, s: 1e6 * t / (M0 * N * s)            # noqa: E731  temps par pas (µs)
    L = [f"# C1, {name} ({M0} points)", "",
         "| method | parameter | RMSE | time (s) | mean steps/walk | per-walk std | time/step (µs) | sigma_bar |",
         "|---|---|---|---|---|---|---|---|"]
    for n, e, t in d["fd"]:
        L.append(f"| FD | n = {int(n)} | {e:.2e} | {t:.3f} | – | – | – | – |")
    for h, N, e, t, s, _, sd in d["em"]:
        L.append(f"| Euler–Maruyama | h = {h:.0e}, N = {int(N)} | {e:.2e} | {t:.3f} | {s:.0f} | {sd:.3f} "
                 f"| {us(t, N, s):.2f} | – |")
    for N, e, t, s, sb, sd in d["wos"]:
        L.append(f"| WoS (delta tracking) | N = {int(N)}, ε = {float(d['eps_wos']):.0e} | {e:.2e} | {t:.3f} "
                 f"| {s:.1f} | {sd:.3f} | {us(t, N, s):.2f} | {sb:.1f} |")

    if len(d["wos"]):
        # estimations les plus fiables : le plus grand N de chaque méthode
        em, wo = d["em"][-1], d["wos"][-1]
        var_ratio = (wo[5] / em[6]) ** 2
        tw_em, tw_wo = em[3] / (M0 * em[1]), wo[2] / (M0 * wo[0])      # temps par marche
        L += ["", "Per-walk variance and cost (largest N of each method):", "",
              "| quantity | Euler–Maruyama | WoS (delta tracking) | ratio WoS / EM |", "|---|---|---|---|",
              f"| per-walk std | {em[6]:.3f} | {wo[5]:.3f} | {wo[5] / em[6]:.2f} |",
              f"| per-walk variance | {em[6] ** 2:.3f} | {wo[5] ** 2:.3f} | {var_ratio:.2f} |",
              f"| mean steps/walk | {em[4]:.0f} | {wo[3]:.1f} | {wo[3] / em[4]:.3f} |",
              f"| time/walk (µs) | {1e6 * tw_em:.1f} | {1e6 * tw_wo:.1f} | {tw_wo / tw_em:.2f} |",
              f"| time/step (µs) | {us(em[3], em[1], em[4]):.2f} | {us(wo[2], wo[0], wo[3]):.2f} "
              f"| {us(wo[2], wo[0], wo[3]) / us(em[3], em[1], em[4]):.1f} |",
              f"| variance × time/walk (µs) | {em[6] ** 2 * 1e6 * tw_em:.2f} | {wo[5] ** 2 * 1e6 * tw_wo:.2f} "
              f"| {var_ratio * tw_wo / tw_em:.2f} |",
              "", "EM per-walk std excludes the time-discretisation bias, which is reported in the RMSE."]

    L += ["", "| target RMSE | t_FD (s) | M* (Euler–Maruyama) | M* (WoS) |", "|---|---|---|---|"]

    def f(v):
        if not np.isfinite(v):
            return "target not reached"
        return f"{v:.2g} (FD cheaper for every M ≥ 1)" if v < 1 else f"{v:.3g}"
    for tg in TARGETS_TABLE:
        t_fd, ms = crossover(d, tg)
        L.append(f"| {tg:g} | {t_fd:.2g} | {f(ms.get('em', np.nan))} | {f(ms.get('wos', np.nan))} |")
    L += ["", "M* : number of query points above which FD (one solve, cost independent of M) is "
              "cheaper than the pointwise method, at equal target RMSE."]
    path = f"{RESULTS_DIR}/c1_{name}_table.md"
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[table] {path}")


# ---------------------------------------------------------------- figures (format une colonne)
def plot(name):
    d = load_results(f"c1_{name}")
    plt = apply_style()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.markersize": 3.5})
    M0 = int(d["M"])
    curves = _curves(d)
    markers = {"fd": "s-", "em": "o-", "wos": "^-"}

    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    for k, (err, t, _) in curves.items():
        ax.loglog(t, err, markers[k], color=COLORS[k], label=LABELS[k])
    ax.axhline(TARGET, ls=":", color="gray", lw=0.8)
    ax.set_xlabel("wall-clock time (s)")
    ax.set_ylabel(f"RMSE ({M0} points)")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, f"c1_{name}_error_time")

    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    t_fd, ms = crossover(d, TARGET)
    for k, (err, t, per_point) in curves.items():
        tt = _time_to_target(err, t, TARGET)
        if np.isnan(tt):
            print(f"{LABELS[k]} n'atteint pas l'erreur {TARGET:g} : omis de la figure 2.")
            continue
        ax.loglog(MS, tt / M0 * MS if per_point else np.full(len(MS), tt), markers[k][1:], color=COLORS[k], label=LABELS[k])
    for k, m in ms.items():
        if np.isfinite(m) and MS[0] <= m <= MS[-1]:
            ax.axvline(m, ls=":", color="gray", lw=0.8)
            ax.annotate(f"$M^*\\approx{m:.0f}$", (m, ax.get_ylim()[0]), xytext=(3, 3),
                        textcoords="offset points", fontsize=7, color="gray")
    ax.set_xlabel("number of query points $M$")
    ax.set_ylabel(f"time to RMSE $\\leq$ {TARGET:g} (s)")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, f"c1_{name}_time_vs_M")
    write_table(name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--problem", choices=PROBLEMS, nargs="*", default=PROBLEMS)
    args = ap.parse_args()
    for name in args.problem:
        print(f"===== {name}")
        if not args.plot_only:
            run(name)
        plot(name)
