"""
navigation/domain_scaling_nav.py — Domain-Scale Crossover (WoS vs. Finite Differences)
MVA GDA Project (Student C) — Experiment N1 bis (Open / Padded Obstacle Room)

Usage:
    python -m navigation.domain_scaling_nav
"""

import sys
import time
from pathlib import Path
from typing import Tuple

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from navigation.harmonic_nav import navigate_robot  # noqa: E402
from wos.core import (  # noqa: E402
    Array,
    Problem,
    csg_difference,
    csg_union,
    sdf_box,
    sdf_disk,
)

STYLE_PATH = ROOT_DIR / "style.mplstyle"
if STYLE_PATH.exists():
    plt.style.use(str(STYLE_PATH))


def make_padded_room_problem(L: float = 1.0) -> Tuple[Problem, dict]:
    """
    Same local obstacles and circular goal inside [0, 1]^2 as N1,
    inside an expanding square room [0, L]^2 (L >= 1).
    """
    goal_center = (0.82, 0.82)
    goal_radius = 0.05
    obstacles = [
        {"type": "disk", "center": (0.35, 0.35), "radius": 0.08},
        {"type": "disk", "center": (0.68, 0.42), "radius": 0.08},
        {"type": "box", "center": (0.42, 0.74), "half_size": (0.11, 0.10)},
    ]

    def room_sdf(x: Array) -> Array:
        return sdf_box(x, center=(0.5 * L, 0.5 * L), half_size=(0.5 * L, 0.5 * L))

    def obs_sdf(x: Array) -> Array:
        d1 = sdf_disk(x, center=(0.35, 0.35), radius=0.08)
        d2 = sdf_disk(x, center=(0.68, 0.42), radius=0.08)
        d3 = sdf_box(x, center=(0.42, 0.74), half_size=(0.11, 0.10))
        return csg_union(csg_union(d1, d2), d3)

    def goal_sdf(x: Array) -> Array:
        return sdf_disk(x, center=goal_center, radius=goal_radius)

    def domain_sdf(x: Array) -> Array:
        return csg_difference(room_sdf(x), csg_union(obs_sdf(x), goal_sdf(x)))

    def boundary_g(x_bar: Array) -> Array:
        return np.where(goal_sdf(x_bar) <= 2e-3, 0.0, 1.0)

    pb = Problem(sdf=domain_sdf, g=boundary_g)
    meta = {
        "start": np.array([0.18, 0.18]),
        "goal_center": np.array(goal_center),
        "goal_radius": goal_radius,
        "obstacles": obstacles,
        "goal_sdf": goal_sdf,
        "L": L,
    }
    return pb, meta


def benchmark_fd_solve(pb: Problem, goal_sdf, L: float, h: float = 0.01) -> Tuple[float, int]:
    """Assembles and solves the 5-point sparse Laplacian on [0, L]^2 at fixed step h."""
    t0 = time.perf_counter()
    n = int(round(L / h)) + 1
    xs = np.linspace(0.0, L, n)
    XX, YY = np.meshgrid(xs, xs, indexing="ij")
    pts = np.stack([XX.ravel(), YY.ravel()], axis=-1)

    interior = (pb.sdf(pts) < -0.5 * h).reshape(n, n)
    is_goal = (goal_sdf(pts) <= 0.6 * h).reshape(n, n)

    idx_map = -np.ones((n, n), dtype=np.int64)
    n_unknowns = int(np.sum(interior))
    idx_map[interior] = np.arange(n_unknowns)

    ii, jj = np.where(interior)
    u_idx = idx_map[ii, jj]
    rows = [u_idx]
    cols = [u_idx]
    vals = [np.full(n_unknowns, 4.0)]
    rhs = np.zeros(n_unknowns, dtype=np.float64)

    for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        ni, nj = ii + di, jj + dj
        in_dom = interior[ni, nj]
        rows.append(u_idx[in_dom])
        cols.append(idx_map[ni[in_dom], nj[in_dom]])
        vals.append(np.full(np.sum(in_dom), -1.0))

        on_wall = (~in_dom) & (~is_goal[ni, nj])
        rhs[u_idx[on_wall]] += 1.0

    A = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_unknowns, n_unknowns),
    )
    _ = spla.spsolve(A, rhs)
    return time.perf_counter() - t0, n_unknowns


def run_experiment_n1_bis(fig_dir: Path) -> None:
    print("\n--- Running Experiment N1 bis (Domain-Scale Crossover: WoS vs. FD) ---")
    L_values = [1.0, 2.0, 4.0, 8.0, 12.0, 16.0]
    h_fd = 0.01
    n_walks = 16384

    wos_times = []
    fd_times = []
    trajectories = {}

    for L in L_values:
        pb, meta = make_padded_room_problem(L=L)
        res_wos = navigate_robot(
            pb,
            start=meta["start"],
            goal_sdf=meta["goal_sdf"],
            step_size=0.022,
            n_walks=n_walks,
            max_nav_steps=110,
            seed=42,
        )
        t_fd, n_nodes = benchmark_fd_solve(pb, meta["goal_sdf"], L=L, h=h_fd)

        wos_times.append(res_wos["time_s"])
        fd_times.append(t_fd)
        trajectories[L] = (meta, res_wos)
        print(
            f"  L={L:4.1f} | WoS: {res_wos['time_s']:5.2f}s ({res_wos['steps']:2d} steps, {res_wos['status']}) "
            f"| FD ({n_nodes:7d} nodes): {t_fd:6.3f}s"
        )

# --- Plot N1 bis (3 panels: Full Scale, Local Zoom, Runtime Crossover) ---
    fig, (ax0, ax1, ax2) = plt.subplots(
        1, 3, figsize=(16.2, 4.9), gridspec_kw={"width_ratios": [1.0, 1.0, 1.18]}
    )
    meta_ref, _ = trajectories[1.0]
    L_view = max(L_values)

    # Panel 1: Full [0, 16]^2 domain showing scale disparity
    for L_box, c_box, ls_box in [
        (1.0, "#377eb8", "-"),
        (2.0, "#888888", "--"),
        (4.0, "#888888", "--"),
        (8.0, "#1b9e77", "--"),
        (16.0, "#e41a1c", "-."),
    ]:
        ax0.add_patch(
            patches.Rectangle(
                (0, 0), L_box, L_box, facecolor="none", edgecolor=c_box, linestyle=ls_box, lw=1.2, zorder=2
            )
        )
        if L_box == 1.0:
            ax0.text(1.18, 0.85, "$L=1$", ha="left", va="center", fontsize=8.0, color=c_box, fontweight="bold")
        else:
            ax0.text(
                L_box - 0.25, L_box - 0.25, f"$L={L_box:.0f}$", ha="right", va="top", fontsize=8.0, color=c_box, fontweight="bold"
            )

    for obs in meta_ref["obstacles"]:
        if obs["type"] == "disk":
            p = patches.Circle(obs["center"], obs["radius"], facecolor="#2b2b2b", edgecolor="black", lw=0.7, zorder=4)
        else:
            cx, cy = obs["center"]
            hx, hy = obs["half_size"]
            p = patches.Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, facecolor="#2b2b2b", edgecolor="black", lw=0.7, zorder=4)
        ax0.add_patch(p)

    ax0.add_patch(patches.Circle(meta_ref["goal_center"], meta_ref["goal_radius"], facecolor="#2ca02c", edgecolor="black", lw=0.7, zorder=5))
    ax0.scatter(*meta_ref["start"], color="gold", edgecolor="black", s=28, zorder=6)

    for L_show, col, ls in [(1.0, "#377eb8", "-"), (8.0, "#1b9e77", "--"), (16.0, "#e41a1c", "-.")]:
        path = trajectories[L_show][1]["path"]
        ax0.plot(path[:, 0], path[:, 1], color=col, linestyle=ls, lw=1.4, zorder=5)

    ax0.set_xlim(-0.25, L_view + 0.35)
    ax0.set_ylim(-0.25, L_view + 0.35)
    ax0.set_aspect("equal")
    ax0.set_title(f"Full Domain $[0, {L_view:.0f}]^2$: Open Space Scale")
    ax0.set_xlabel("$x_1$")
    ax0.set_ylabel("$x_2$")
    ax0.grid(True, linestyle="--", alpha=0.35)

    # Panel 2: Local zoom [0, 1]^2 showing trajectories clearly
    for obs in meta_ref["obstacles"]:
        if obs["type"] == "disk":
            p = patches.Circle(obs["center"], obs["radius"], facecolor="#2b2b2b", edgecolor="black", lw=1.2, zorder=4)
        else:
            cx, cy = obs["center"]
            hx, hy = obs["half_size"]
            p = patches.Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, facecolor="#2b2b2b", edgecolor="black", lw=1.2, zorder=4)
        ax1.add_patch(p)

    ax1.add_patch(
        patches.Circle(meta_ref["goal_center"], meta_ref["goal_radius"], facecolor="#2ca02c", edgecolor="black", lw=1.2, zorder=5, label="Goal ($u=0$)")
    )
    ax1.scatter(*meta_ref["start"], color="gold", edgecolor="black", s=85, zorder=6, label="Start $x_0$")

    for L_show, col, ls in [(1.0, "#377eb8", "-"), (8.0, "#1b9e77", "--"), (16.0, "#e41a1c", "-.")]:
        _, r = trajectories[L_show]
        path = r["path"]
        ax1.plot(
            path[:, 0],
            path[:, 1],
            color=col,
            linestyle=ls,
            lw=2.1,
            label=f"$L={L_show:.0f}$ [{r['steps']} steps, {r['time_s']:.2f}s]",
            zorder=5,
        )

    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_aspect("equal")
    ax1.set_title("Local Zoom $[0, 1]^2$: WoS Trajectories")
    ax1.set_xlabel("$x_1$")
    ax1.set_ylabel("$x_2$")
    ax1.legend(loc="lower right", fontsize=8.3, framealpha=0.92)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel 3: Runtime scaling O(L^2) vs O(log L) (unchanged)
    ax2.loglog(
        L_values,
        fd_times,
        marker="s",
        markersize=7,
        lw=2.3,
        color="#e41a1c",
        label=f"Uniform FD ($h={h_fd}$, $\\mathcal{{O}}(L^2)$ nodes)",
    )
    ax2.loglog(
        L_values,
        wos_times,
        marker="o",
        markersize=7,
        lw=2.3,
        color="#377eb8",
        label=f"Point-wise WoS ($N={n_walks}$, $\\mathcal{{O}}(\\log L)$ steps)",
    )
    ax2.set_xlabel("Outer domain side length $L$")
    ax2.set_ylabel("Total wall-clock time (s)")
    ax2.set_title("Domain-Scale Crossover: Grid vs. WoS")
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    out_path = fig_dir / "n1_bis_domain_scaling.png"
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    figures_dir = ROOT_DIR / "figures/C"
    figures_dir.mkdir(parents=True, exist_ok=True)
    run_experiment_n1_bis(figures_dir)