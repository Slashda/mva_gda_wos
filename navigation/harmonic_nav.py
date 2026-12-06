"""
navigation/harmonic_nav.py — Harmonic Potential Robot Navigation via Walk on Spheres
MVA GDA Project (Student C) — Experiments N1 (Obstacle Room) & N3 (Narrow Corridor Breakdown)

Usage:
    python -m navigation.harmonic_nav
"""

import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Ensure project root is importable when running directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from wos.core import (
    Array,
    Problem,
    csg_difference,
    csg_union,
    estimate_gradient,
    sdf_box,
    sdf_disk,
    solve_wos,
)

# Use shared matplotlib stylesheet if available
STYLE_PATH = ROOT_DIR / "style.mplstyle"
if STYLE_PATH.exists():
    plt.style.use(str(STYLE_PATH))


# =============================================================================
# 1. ENVIRONMENT DEFINITIONS (EXPOSED AS `Problem` FOR STUDENT A / BASELINE C4)
# =============================================================================

def make_room_problem(
    goal_center: Tuple[float, float] = (0.82, 0.82),
    goal_radius: float = 0.05,
) -> Tuple[Problem, dict]:
    """
    Creates a 2D square room [0, 1]^2 with three interior obstacles and a circular goal.
    Dirichlet BCs: u = 0 on the goal boundary, u = 1 on outer walls and obstacles.
    """
    obstacles = [
        {"type": "disk", "center": (0.35, 0.35), "radius": 0.08},
        {"type": "disk", "center": (0.68, 0.42), "radius": 0.08},
        {"type": "box", "center": (0.42, 0.74), "half_size": (0.11, 0.10)},
    ]

    def room_sdf(x: Array) -> Array:
        return sdf_box(x, center=(0.5, 0.5), half_size=(0.5, 0.5))

    def obs_sdf(x: Array) -> Array:
        d1 = sdf_disk(x, center=(0.35, 0.35), radius=0.08)
        d2 = sdf_disk(x, center=(0.68, 0.42), radius=0.08)
        d3 = sdf_box(x, center=(0.42, 0.74), half_size=(0.11, 0.10))
        return csg_union(csg_union(d1, d2), d3)

    def goal_sdf(x: Array) -> Array:
        return sdf_disk(x, center=goal_center, radius=goal_radius)

    def domain_sdf(x: Array) -> Array:
        # Negative inside free space, zero on walls/obstacles/goal, positive outside
        return csg_difference(room_sdf(x), csg_union(obs_sdf(x), goal_sdf(x)))

    def boundary_g(x_bar: Array) -> Array:
        # 0 on goal boundary, 1 on walls and obstacles
        is_goal = goal_sdf(x_bar) <= 2e-3
        return np.where(is_goal, 0.0, 1.0)

    pb = Problem(sdf=domain_sdf, g=boundary_g)
    meta = {
        "start": np.array([0.18, 0.18]),
        "goal_center": np.array(goal_center),
        "goal_radius": goal_radius,
        "obstacles": obstacles,
        "goal_sdf": goal_sdf,
    }
    return pb, meta


def make_corridor_problem(
    width: float = 0.20,
    length: float = 0.80,
) -> Tuple[Problem, dict]:
    """
    Creates a narrow rectangular corridor of given width and length.
    In a 2D strip of width W, the harmonic potential decays as exp(-pi * dx / W),
    causing Monte Carlo gradient noise to overwhelm the true signal far from the goal.
    """
    x_min, x_max = 0.5 - length / 2.0, 0.5 + length / 2.0
    goal_radius = min(0.035, 0.28 * width)
    goal_center = (x_max - 0.07, 0.5)
    start_pt = np.array([x_min + 0.08, 0.5])

    def corridor_sdf(x: Array) -> Array:
        return sdf_box(x, center=(0.5, 0.5), half_size=(length / 2.0, width / 2.0))

    def goal_sdf(x: Array) -> Array:
        return sdf_disk(x, center=goal_center, radius=goal_radius)

    def domain_sdf(x: Array) -> Array:
        return csg_difference(corridor_sdf(x), goal_sdf(x))

    def boundary_g(x_bar: Array) -> Array:
        is_goal = goal_sdf(x_bar) <= 2e-3
        return np.where(is_goal, 0.0, 1.0)

    pb = Problem(sdf=domain_sdf, g=boundary_g)
    meta = {
        "start": start_pt,
        "goal_center": np.array(goal_center),
        "goal_radius": goal_radius,
        "width": width,
        "length": length,
        "x_bounds": (x_min, x_max),
        "goal_sdf": goal_sdf,
    }
    return pb, meta


# =============================================================================
# 2. VIRTUAL ROBOT TRAJECTORY INTEGRATOR
# =============================================================================

def navigate_robot(
    problem: Problem,
    start: Array,
    goal_sdf,
    step_size: float = 0.02,
    n_walks: int = 256,
    max_nav_steps: int = 120,
    eps: float = 1e-4,
    seed: int = 0,
) -> Dict:
    """
    Integrates the robot path x_{t+1} = x_t - h * grad u(x_t) / ||grad u(x_t)||
    using point-wise WoS gradient estimates (no global grid solve).
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(start, dtype=np.float64).copy()
    path = [x.copy()]
    grad_norms = []
    status = "timeout"

    t0 = time.perf_counter()
    for _ in range(max_nav_steps):
        # Check if robot reached the goal buffer zone
        if goal_sdf(x[None, :])[0] <= 0.012:
            status = "goal"
            break

        # Check collision with walls or obstacles
        if problem.sdf(x[None, :])[0] >= -1e-3:
            status = "collision"
            break

        step_seed = int(rng.integers(0, 2**31 - 1))
        grad = estimate_gradient(
            problem,
            x,
            n_walks=n_walks,
            eps=eps,
            use_control_variate=True,
            seed=step_seed,
        )
        norm = float(np.linalg.norm(grad))
        grad_norms.append(norm)

        if norm < 1e-12:
            direction = rng.normal(size=2)
            direction /= np.linalg.norm(direction)
        else:
            direction = -grad / norm

        x = x + step_size * direction
        path.append(x.copy())

    elapsed = time.perf_counter() - t0
    return {
        "path": np.array(path),
        "status": status,
        "steps": len(path) - 1,
        "time_s": elapsed,
        "grad_norms": np.array(grad_norms),
    }


# =============================================================================
# 3. EXPERIMENT N1: ROOM WITH OBSTACLES (PATCHED VISUALIZATION)
# =============================================================================

def run_experiment_n1(fig_dir: Path) -> None:
    print("--- Running Experiment N1 (Room with obstacles) ---")
    pb, meta = make_room_problem()
    walk_budgets = [1024, 2048,4096, 8192, 16384, 32768]
    colors = [ "#1b9e77", "#e7298a","#5721d6", "#e79395", "#377eb8", "#fdb462"]

    results = {}
    for N in walk_budgets:
        res = navigate_robot(
            pb,
            start=meta["start"],
            goal_sdf=meta["goal_sdf"],
            step_size=0.022,
            n_walks=N,
            max_nav_steps=110,
            seed=42,
        )
        results[N] = res
        print(f"  N={N:4d} walks/step -> status={res['status']:9s} | steps={res['steps']:3d} | time={res['time_s']:.2f}s")

    # Compute a background potential map ONLY for visualization clarity
    grid_n = 80
    xs = np.linspace(0.015, 0.985, grid_n)
    ys = np.linspace(0.015, 0.985, grid_n)
    XX, YY = np.meshgrid(xs, ys)
    pts = np.stack([XX.ravel(), YY.ravel()], axis=-1)
    inside = pb.sdf(pts) < -1e-3
    U_grid = np.full(pts.shape[0], np.nan)
    U_grid[inside] = solve_wos(pb, pts[inside], n_walks=128, eps=1e-3, seed=0)
    U_grid = U_grid.reshape(grid_n, grid_n)

    # --- Plot N1 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.4), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Left panel: Potential contours, obstacles, and robot paths
    im = ax1.contourf(XX, YY, U_grid, levels=22, cmap="YlGnBu_r", alpha=0.82)
    ax1.contour(XX, YY, U_grid, levels=14, colors="white", linewidths=0.5, alpha=0.45)
    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    cbar.set_label("Harmonic Potential $u(x)$ (visualization only)")

    # Draw obstacles and goal
    for obs in meta["obstacles"]:
        if obs["type"] == "disk":
            patch = patches.Circle(obs["center"], obs["radius"], facecolor="#2b2b2b", edgecolor="black", lw=1.2, zorder=4)
        else:
            cx, cy = obs["center"]
            hx, hy = obs["half_size"]
            patch = patches.Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, facecolor="#2b2b2b", edgecolor="black", lw=1.2, zorder=4)
        ax1.add_patch(patch)

    goal_patch = patches.Circle(meta["goal_center"], meta["goal_radius"], facecolor="#2ca02c", edgecolor="white", lw=1.5, zorder=5, label="Goal ($u=0$)")
    ax1.add_patch(goal_patch)
    ax1.scatter(*meta["start"], color="gold", edgecolor="black", s=90, zorder=6, label="Start $x_0$")

    for N, col in zip(walk_budgets, colors):
        path = results[N]["path"]
        st = results[N]["status"]
        tag = f"{results[N]['steps']} steps" if st == "goal" else f"fail ({st})"
        ax1.plot(path[:, 0], path[:, 1], color=col, lw=2.2, label=f"$N={N}$ [{tag}]", zorder=5)

    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_aspect("equal")
    ax1.set_title("N1: Point-Wise WoS Gradient Navigation (No Global Solve)")
    ax1.set_xlabel("$x_1$")
    ax1.set_ylabel("$x_2$")
    ax1.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    # Right panel: Trajectory length & computation time vs. N
    steps_list = [results[N]["steps"] for N in walk_budgets]
    times_list = [results[N]["time_s"] for N in walk_budgets]
    statuses = [results[N]["status"] for N in walk_budgets]
    bar_colors = ["#377eb8" if st == "goal" else "#999999" for st in statuses]
    x_pos = np.arange(len(walk_budgets))

    bars = ax2.bar(x_pos - 0.17, steps_list, width=0.34, color=bar_colors, label="Steps (blue=goal, gray=fail)")
    ax2.set_ylabel("Navigation steps", color="#377eb8")
    ax2.tick_params(axis="y", labelcolor="#377eb8")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"N={N}" for N in walk_budgets])
    ax2.set_ylim(0, max(steps_list) * 1.28)

    ax2_twin = ax2.twinx()
    ax2_twin.plot(x_pos + 0.17, times_list, color="#e41a1c", marker="o", lw=2.2, label="Total CPU time (s)")
    ax2_twin.set_ylabel("Total CPU time (s)", color="#e41a1c")
    ax2_twin.tick_params(axis="y", labelcolor="#e41a1c")
    ax2_twin.set_ylim(0, max(times_list) * 1.28)

    for bar, st_val, status in zip(bars, steps_list, statuses):
        lbl = f"{st_val}" if status == "goal" else f"fail\n({st_val})"
        col_txt = "#377eb8" if status == "goal" else "#666666"
        ax2.text(bar.get_x() + bar.get_width() / 2, st_val + 1.5, lbl, ha="center", va="bottom", fontsize=8.5, color=col_txt, fontweight="bold")

    ax2.set_title("Accuracy vs. Runtime Trade-off")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    out_path = fig_dir / "n1_room_trajectories.png"
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved: {out_path}")



# =============================================================================
# 4. EXPERIMENT N3: NARROW CORRIDOR FAILURE (EXPONENTIAL GRADIENT DECAY & SNR)
# =============================================================================

def estimate_gradient_snr(
    problem: Problem,
    points: Array,
    n_walks: int = 256,
    n_trials: int = 30,
    seed: int = 123,
) -> Tuple[Array, Array]:
    """
    Measures empirical Signal-to-Noise Ratio (SNR) of the WoS gradient estimator:
        SNR(x) = ||E[grad_hat]|| / sqrt(E[||grad_hat - E[grad_hat]||^2])
    """
    rng = np.random.default_rng(seed)
    M = points.shape[0]
    samples = np.zeros((n_trials, M, 2), dtype=np.float64)
    for t in range(n_trials):
        samples[t] = estimate_gradient(
            problem,
            points,
            n_walks=n_walks,
            use_control_variate=True,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
    mean_grad = np.mean(samples, axis=0)
    signal_norm = np.linalg.norm(mean_grad, axis=-1)
    noise_rms = np.sqrt(np.mean(np.sum((samples - mean_grad[None, :, :]) ** 2, axis=-1), axis=0))
    snr = signal_norm / np.maximum(noise_rms, 1e-15)
    return signal_norm, snr


def run_experiment_n3(fig_dir: Path) -> None:
    print("\n--- Running Experiment N3 (Narrow Corridor Breakdown) ---")
    widths = [0.36, 0.27, 0.24, 0.16, 0.11]
    n_walks_eval = 256
    n_trials_nav = 12

    snr_curves = {}
    success_rates = []
    sample_paths = {}

    for W in widths:
        pb, meta = make_corridor_problem(width=W, length=0.76)
        x_min, x_max = meta["x_bounds"]
        # Probe points along corridor centerline from start toward goal
        probe_x = np.linspace(x_min + 0.08, meta["goal_center"][0] - meta["goal_radius"] - 0.04, 10)
        probe_pts = np.stack([probe_x, np.full_like(probe_x, 0.5)], axis=-1)
        dist_to_goal = meta["goal_center"][0] - probe_x

        _, snr = estimate_gradient_snr(pb, probe_pts, n_walks=n_walks_eval, n_trials=25, seed=7)
        snr_curves[W] = (dist_to_goal, snr)

        # Run multiple robot navigation trials to compute success rate
        successes = 0
        kept_paths = []
        for trial in range(n_trials_nav):
            res = navigate_robot(
                pb,
                start=meta["start"],
                goal_sdf=meta["goal_sdf"],
                step_size=0.018,
                n_walks=n_walks_eval,
                max_nav_steps=80,
                seed=1000 + trial,
            )
            if res["status"] == "goal":
                successes += 1
            if len(kept_paths) < 4:
                kept_paths.append(res)

        rate = 100.0 * successes / n_trials_nav
        success_rates.append(rate)
        sample_paths[W] = (meta, kept_paths)
        print(f"  Width W={W:.2f} -> Start SNR={snr[0]:.3f} | Success rate={rate:5.1f}% ({successes}/{n_trials_nav})")

    # --- Plot N3 ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

    # Panel 1: Visual illustration of success (W = 0.36) vs failure (W = 0.11)
    # Left panel: 3 stacked corridors (Wide, Transition W=0.30, Narrow)
    show_widths = [0.36, 0.27, 0.11]
    y_offsets = [0.24, -0.15, -0.42]  # centres en y = 0.74, 0.35 et 0.08
    ax0 = axes[0]
    for idx_show, (W_show, y_offset) in enumerate(zip(show_widths, y_offsets)):
        meta_s, paths_s = sample_paths[W_show]
        x_min, x_max = meta_s["x_bounds"]
        rect = patches.Rectangle(
            (x_min, 0.5 - W_show / 2 + y_offset),
            x_max - x_min,
            W_show,
            facecolor="#f4f4f4",
            edgecolor="black",
            lw=1.4,
        )
        ax0.add_patch(rect)
        gc = meta_s["goal_center"]
        g_circ = patches.Circle((gc[0], gc[1] + y_offset), meta_s["goal_radius"], facecolor="#2ca02c", edgecolor="black", zorder=4)
        ax0.add_patch(g_circ)
        ax0.scatter(meta_s["start"][0], meta_s["start"][1] + y_offset, color="gold", edgecolor="black", s=60, zorder=5)

        for p_res in paths_s[:3]:
            p = p_res["path"]
            c = "#1b9e77" if p_res["status"] == "goal" else "#d95f02"
            ax0.plot(p[:, 0], p[:, 1] + y_offset, color=c, lw=1.6, alpha=0.85, zorder=4)

        title_corridor = (
            f"Corridor $W={W_show:.2f}$ (green=goal, orange=fail)"
            if idx_show == 0
            else f"Corridor $W={W_show:.2f}$"
        )
        ax0.text(0.5, 0.5 + W_show / 2 + y_offset + 0.02, title_corridor, ha="center", fontsize=8.5, fontweight="bold")

    ax0.set_xlim(0.09, 0.91)
    ax0.set_ylim(0.01, 0.99)
    ax0.set_xticks([])
    ax0.set_yticks([])
    ax0.set_title("Trajectories Across Corridor Widths")


    # Panel 2: Exponential decay of Gradient SNR along corridor
    ax1 = axes[1]
    palette = ["#1b9e77", "#377eb8", "#984ea3", "#e41a1c"]
    for W, col in zip(widths, palette):
        dist, snr = snr_curves[W]
        ax1.semilogy(dist, snr, marker="o", lw=2.0, color=col, label=f"$W = {W:.2f}$")

    ax1.axhline(1.0, color="black", linestyle="--", lw=1.2, label="Noise threshold ($\\mathrm{SNR}=1$)")
    ax1.set_xlabel("Distance to goal $\\Delta x$")
    ax1.set_ylabel("Gradient SNR ($\\|\\mathbb{E}[\\widehat{\\nabla u}]\\| / \\sigma_{\\mathrm{MC}}$)")
    ax1.set_title(f"Exponential Decay of Gradient SNR ($N={n_walks_eval}$)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5)

    # Panel 3: Navigation success rate drop as corridor narrows
    ax2 = axes[2]
    ax2.plot(widths, success_rates, marker="s", markersize=8, lw=2.4, color="#d95f02")
    ax2.fill_between(widths, 0, success_rates, color="#d95f02", alpha=0.15)
    for w_val, r_val in zip(widths, success_rates):
        ax2.text(w_val, r_val + 4.0, f"{r_val:.0f}%", ha="center", fontsize=9.5, fontweight="bold")
    ax2.set_xlabel("Corridor width $W$")
    ax2.set_ylabel("Robot success rate (%)")
    ax2.set_ylim(0, 115)
    ax2.invert_xaxis()  # Show narrowing from left to right
    ax2.set_title("Failure Transition as Corridor Narrows")
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    out_path = fig_dir / "n3_corridor_failure.png"
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    figures_dir = ROOT_DIR / "figures/C"
    figures_dir.mkdir(parents=True, exist_ok=True)

    run_experiment_n1(figures_dir)
    run_experiment_n3(figures_dir)
