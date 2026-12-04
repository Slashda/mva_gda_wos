"""C2 : le peigne. Erreur FD en fonction de w/h, référence WoS. python baselines/exp_c2.py [--plot-only]"""
import numpy as np

from utils import timer, max_err, ci95, save_results, load_results, parse_cli, apply_style, save_fig, get_wos_solver
from problems import comb
from fd import solve_fd, evaluate

SEED = 2
W, N_TEETH = 0.02, 4
Y_LINE = 0.55
M = 50
N_REF = 100_000
EPS_REF = 1e-6
NS_FD = [17, 33, 65, 129, 257, 513]
NS_PROFILE = [17, 65, 513]
NAME = "c2_comb"


def run():
    rng = np.random.default_rng(SEED)
    p = comb(W, N_TEETH)
    pts = np.stack([np.linspace(0.02, 0.98, M), np.full(M, Y_LINE)], axis=1)

    with timer() as t:
        r = get_wos_solver()(p, pts, N_REF, EPS_REF, rng)
    ref, ref_ci = r["mean"], ci95(r["std"], N_REF)
    print(f"référence WoS : t={t.elapsed:.1f}s, IC max={ref_ci.max():.1e}, pas moyens={r['mean_steps'].mean():.1f}")

    errs, times, ratios, profiles = [], [], [], {}
    for n in NS_FD:
        with timer() as t:
            U, g = solve_fd(p, n)
        u = evaluate(U, g, pts)
        errs.append(max_err(u, ref)); times.append(t.elapsed); ratios.append(W / g["h"])
        profiles[f"profile_{n}"] = u
        print(f"FD n={n:>4d}  w/h={ratios[-1]:5.2f}  err max={errs[-1]:.2e}  t={t.elapsed:.2f}s")

    save_results(NAME, points=pts, ref=ref, ref_ci=ref_ci, ns=NS_FD, errs=errs, times=times,
                 w_over_h=ratios, w=W, n_teeth=N_TEETH, **profiles)


def plot():
    d = load_results(NAME)
    plt = apply_style()

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.loglog(d["w_over_h"], d["errs"], "o-")
    for x, y, n in zip(d["w_over_h"], d["errs"], d["ns"]):
        ax.annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.axvline(1.0, ls=":", color="gray", lw=1)
    ax.axhline(d["ref_ci"].max(), ls="--", color="gray", lw=1, label="IC 95 % de la référence")
    ax.set_xlabel("$w/h$ (largeur de dent / pas de grille)")
    ax.set_ylabel("erreur max de FD sur la ligne")
    ax.set_title(f"Peigne, w = {float(d['w'])}")
    ax.legend(fontsize=8)
    save_fig(fig, "c2_comb_error")

    fig, ax = plt.subplots(figsize=(6, 4))
    x = d["points"][:, 0]
    ax.plot(x, d["ref"], "k-", lw=2, label="WoS (référence)")
    ax.fill_between(x, d["ref"] - d["ref_ci"], d["ref"] + d["ref_ci"], color="k", alpha=0.2)
    for n in NS_PROFILE:
        if f"profile_{n}" in d:
            ax.plot(x, d[f"profile_{n}"], "--", label=f"FD n={n}")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel(f"$u(x_1, {d['points'][0, 1]})$")
    ax.set_title("Profil au-dessus des dents")
    ax.legend(fontsize=8)
    save_fig(fig, "c2_comb_profile")


if __name__ == "__main__":
    args = parse_cli(__doc__)
    if not args.plot_only:
        run()
    plot()
