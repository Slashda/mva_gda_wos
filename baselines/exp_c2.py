"""C2 : le peigne. Erreur FD en fonction de w/h, référence WoS. python baselines/exp_c2.py [--plot-only]"""
import numpy as np

from utils import timer, max_err, ci95, save_results, load_results, parse_cli, apply_style, save_fig, get_wos_solver
from problems import comb
from fd import solve_fd, evaluate

SEED = 2
W, N_TEETH = 0.02, 4
Y_LINE = 0.55
M = 50
N_REF = 400_000
EPS_REF = 1e-6
NS_FD = [9, 17, 33, 65, 129, 257, 513, 1025]
NS_PROFILE = [17, 65, 513]
NAME = "c2_comb"


def run():
    rng = np.random.default_rng(SEED)
    p = comb(W, N_TEETH)
    pts = np.stack([np.linspace(0.02, 0.98, M), np.full(M, Y_LINE)], axis=1)

    with timer() as t:
        r = get_wos_solver()(p, pts, N_REF, EPS_REF, rng)
    ref, ref_ci = r["mean"], ci95(r["std"], N_REF)
    t_ref, ref_steps = t.elapsed, float(r["mean_steps"].mean())
    print(f"référence WoS : t={t_ref:.1f}s ({t_ref / M:.3f}s par point), "
          f"IC max={ref_ci.max():.1e}, pas moyens={ref_steps:.1f}")

    errs, times, ratios, profiles = [], [], [], {}
    for n in NS_FD:
        with timer() as t:
            U, g = solve_fd(p, n)
        u = evaluate(U, g, pts)
        errs.append(max_err(u, ref)); times.append(t.elapsed); ratios.append(W / g["h"])
        profiles[f"profile_{n}"] = u
        print(f"FD n={n:>4d}  w/h={ratios[-1]:5.2f}  err max={errs[-1]:.2e}  t={t.elapsed:.2f}s")

    save_results(NAME, points=pts, ref=ref, ref_ci=ref_ci, t_ref=t_ref, ref_steps=ref_steps,
                 ns=NS_FD, errs=errs, times=times, w_over_h=ratios, w=W, n_teeth=N_TEETH,
                 **profiles)


def plot():
    d = load_results(NAME)
    plt = apply_style()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.markersize": 3.5})

    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    ax.loglog(d["w_over_h"], d["errs"], "o-")
    for x, y, n in zip(d["w_over_h"], d["errs"], d["ns"]):
        ax.annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(3, 3), fontsize=6)
    ax.axvline(1.0, ls=":", color="gray", lw=0.8)
    ax.axhline(d["ref_ci"].max(), ls="--", color="gray", lw=0.8, label="95% CI of the reference")
    ax.set_ylim(top=2.5)                                   # place pour les étiquettes n=...
    ax.set_xlim(right=d["w_over_h"].max() * 2.2)
    ax.set_xlabel("$w/h$ (tooth width / grid step)")
    ax.set_ylabel("max FD error on the line")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, "c2_comb_error")

    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    x = d["points"][:, 0]
    ax.plot(x, d["ref"], "k-", lw=1.5, label="WoS (reference)")
    ax.fill_between(x, d["ref"] - d["ref_ci"], d["ref"] + d["ref_ci"], color="k", alpha=0.2, lw=0)
    for n in NS_PROFILE:
        if f"profile_{n}" in d:
            ax.plot(x, d[f"profile_{n}"], "--", lw=1, label=f"FD n={n}")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel(f"$u(x_1, {d['points'][0, 1]:g})$")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, "c2_comb_profile")


if __name__ == "__main__":
    args = parse_cli(__doc__)
    if not args.plot_only:
        run()
    plot()
