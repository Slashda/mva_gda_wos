"""C3 : biais contre coût, Euler-Maruyama vs WoS, disque chauffé. python baselines/exp_c3.py [--plot-only]

N est augmenté (x4) tant que l'IC à 95 % n'est pas 5 fois plus petit que |biais|,
jusqu'à N_MAX. Si N_MAX est atteint, le biais est indiscernable du bruit :
le point est marqué comme borne supérieure sur la figure.
"""
import numpy as np

from utils import timer, ci95, save_results, load_results, parse_cli, apply_style, save_fig, get_wos_solver
from problems import heated_disk
from em_walk import solve_em

SEED = 3
POINT = np.array([[0.8, 0.0]])
HS = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
EPSS = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
N0 = 100_000
N_MAX_EM = 400_000
N_MAX_WOS = 25_600_000
NAME = "c3_bias_cost"


def _adaptive(solve, N_max, rng):
    """Cumule des paquets de marches jusqu'à IC < |biais|/5 ou N = N_max."""
    ex = heated_disk().exact(POINT)[0]
    s1 = s2 = st = 0.0
    N, n_new, elapsed = 0, N0, 0.0
    while True:
        with timer() as t:
            r = solve(n_new, rng)
        elapsed += t.elapsed
        m, sd = r["mean"][0], r["std"][0]
        s1 += n_new * m
        s2 += (n_new - 1) * sd ** 2 + n_new * m ** 2
        st += n_new * r["mean_steps"][0]
        N += n_new
        mean = s1 / N
        std = np.sqrt(max(s2 - N * mean ** 2, 0) / (N - 1))
        bias, ci = mean - ex, ci95(std, N)
        if ci < abs(bias) / 5 or N >= N_max:
            return bias, ci, st / N, elapsed, N
        n_new = min(3 * N, N_max - N)   # N total x4


def run():
    rng = np.random.default_rng(SEED)
    p = heated_disk()
    solve_wos = get_wos_solver()
    out = {}
    for method, params, N_max in [("em", HS, N_MAX_EM), ("wos", EPSS, N_MAX_WOS)]:
        rows = []
        for v in params:
            if method == "em":
                solve = lambda n, rng, v=v: solve_em(p, POINT, n, v, rng)  # noqa: E731
            else:
                solve = lambda n, rng, v=v: solve_wos(p, POINT, n, v, rng)  # noqa: E731
            bias, ci, steps, t, N = _adaptive(solve, N_max, rng)
            rows.append([v, bias, ci, steps, t, N])
            print(f"{method:3s} param={v:.0e}  biais={bias:+.2e} ± {ci:.1e}  pas={steps:8.1f}  N={N}  t={t:.1f}s")
        out[method] = np.array(rows)
    save_results(NAME, em=out["em"], wos=out["wos"], point=POINT)


def plot():
    d = load_results(NAME)
    plt = apply_style()
    fig, ax = plt.subplots(figsize=(5, 4))
    for key, label, fmt, pname in [("em", "Euler-Maruyama", "o-", "h"), ("wos", "WoS", "s-", "ε")]:
        a = d[key]
        par, bias, ci, steps = a[:, 0], np.abs(a[:, 1]), a[:, 2], a[:, 3]
        resolved = bias > 5 * ci
        line, = ax.plot(steps[resolved], bias[resolved], fmt, label=label)
        ax.errorbar(steps[resolved], bias[resolved], yerr=ci[resolved], fmt="none", ecolor=line.get_color(), capsize=3)
        if np.any(~resolved):   # biais non résolu : on trace l'IC comme borne supérieure
            ax.plot(steps[~resolved], np.maximum(bias[~resolved], ci[~resolved]), "v", color=line.get_color(),
                    mfc="none", label=f"{label} (borne sup., biais < IC)")
        for x, y, v in zip(steps, np.maximum(bias, ci), par):
            ax.annotate(f"{pname}={v:.0e}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("nombre moyen de pas par marche")
    ax.set_ylabel(r"$|$biais$|$ en $x=(0{,}8;\,0)$")
    ax.set_title("Disque chauffé : biais contre coût")
    ax.legend(fontsize=8)
    save_fig(fig, "c3_bias_cost")


if __name__ == "__main__":
    args = parse_cli(__doc__)
    if not args.plot_only:
        run()
    plot()
