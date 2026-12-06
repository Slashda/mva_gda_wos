from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np

# Ensure repository root is on sys.path when running `python navigation/terrain_nav.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wos.core_ext import Problem as ExtProblem  # noqa: E402

try:
    from wos.delta_tracking import sigma_prime_bounds, solve_dt  # noqa: E402
except ImportError:
    from repro.delta_tracking import sigma_prime_bounds, solve_dt  # noqa: E402

Array = np.ndarray


def make_terrain_problem(
    alpha_min: float = 0.04,
    mud_center: Tuple[float, float] = (0.50, 0.50),
    mud_width: float = 0.14,
    goal_center: Tuple[float, float] = (0.82, 0.78),
    goal_radius: float = 0.11,
) -> Tuple[ExtProblem, dict]:
    """
    2D square room [0, 1]^2 with no hard interior obstacles, but a smooth Gaussian
    patch of difficult terrain ('mud') where conductivity alpha(x) drops to alpha_min.
    """
    cx, cy = mud_center
    center_arr = np.array([cx, cy], dtype=float)
    goal_arr = np.array(goal_center, dtype=float)
    w2 = mud_width ** 2
    amp = 1.0 - alpha_min  # alpha(x) = 1 - amp * exp(-||x - c||^2 / (2 w^2))

    def room_sdf(x: Array) -> Array:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return np.max(np.abs(x - 0.5) - 0.5, axis=-1)

    def goal_sdf(x: Array) -> Array:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return np.linalg.norm(x - goal_arr, axis=-1) - goal_radius

    def domain_sdf(x: Array) -> Array:
        # Interior of room (< 0) and exterior of goal (> 0) -> max(room_sdf, -goal_sdf) < 0
        return np.maximum(room_sdf(x), -goal_sdf(x))

    def boundary_g(x_bar: Array) -> Array:
        is_goal = goal_sdf(x_bar) <= 2e-3
        return np.where(is_goal, 0.0, 1.0)

    def alpha_fn(x: Array) -> Array:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        r2 = np.sum((x - center_arr) ** 2, axis=-1)
        return 1.0 - amp * np.exp(-0.5 * r2 / w2)

    def grad_alpha_fn(x: Array) -> Array:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        diff = x - center_arr
        r2 = np.sum(diff ** 2, axis=-1, keepdims=True)
        phi = np.exp(-0.5 * r2 / w2)
        return (amp / w2) * diff * phi

    def lap_alpha_fn(x: Array) -> Array:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        r2 = np.sum((x - center_arr) ** 2, axis=-1)
        phi = np.exp(-0.5 * r2 / w2)
        # 2D Laplacian: div((x - c) * phi) = (2 - r^2 / w^2) * phi
        return amp * ((2.0 * w2 - r2) / (w2 ** 2)) * phi

    pb = ExtProblem(
        sdf=domain_sdf,
        g=boundary_g,
        alpha=alpha_fn,
        grad_alpha=grad_alpha_fn,
        lap_alpha=lap_alpha_fn,
        bbox=(0.0, 1.0, 0.0, 1.0),
        meta={},
    )
    # Cache sigma_prime_bounds once so solve_dt does not re-sample 320k points at each nav step
    pb.meta["sigma_prime_bounds"] = sigma_prime_bounds(pb)

    meta = {
        "start": np.array([0.35, 0.08]),
        "goal_center": goal_arr,
        "goal_radius": goal_radius,
        "mud_center": center_arr,
        "mud_width": mud_width,
        "alpha_min": alpha_min,
        "alpha_fn": alpha_fn,
        "goal_sdf": goal_sdf,
    }
    return pb, meta


def navigate_robot_dt(
    pb: ExtProblem,
    start: Array,
    goal_sdf,
    step_size: float = 0.022,
    n_walks: int = 2048,
    max_nav_steps: int = 90,
    seed: int = 42,
) -> dict:
    """Normalized gradient descent navigation using Delta-Tracking WoS (2022 solver)."""
    rng = np.random.default_rng(seed)
    pos = np.array(start, dtype=float)
    path = [pos.copy()]
    t0 = time.perf_counter()
    status = "timeout"

    for _ in range(max_nav_steps):
        if goal_sdf(pos[None, :])[0] <= 1e-2:
            status = "goal"
            break
        if pb.sdf(pos[None, :])[0] >= -1e-3:
            status = "collision"
            break

        res = solve_dt(
            pb,
            pos[None, :],
            n_walks=n_walks,
            eps=1e-3,
            weight_window=(0.5, 1.5),
            grad=True,
            control_variates=True,
            rng=rng,
        )
        grad = res.grad[0]
        norm = np.linalg.norm(grad)
        if not np.isfinite(norm) or norm < 1e-12:
            direction = rng.normal(size=2)
            direction /= np.linalg.norm(direction)
        else:
            direction = -grad / norm

        pos = pos + step_size * direction
        path.append(pos.copy())

    return {
        "path": np.array(path),
        "status": status,
        "steps": len(path) - 1,
        "time": time.perf_counter() - t0,
    }


def run_experiment_n2(fig_dir: Path) -> None:
    print("\n--- Running Experiment N2 (Variable Terrain Practicability alpha(x)) ---")
    fig_dir.mkdir(parents=True, exist_ok=True)

    alpha_mins = [1.0, 0.25, 0.07, 0.04]
    labels = [
        r"$\alpha_{\min} = 1.00$ (uniform ground)",
        r"$\alpha_{\min} = 0.25$ (soft mud)",
        r"$\alpha_{\min} = 0.07$ (moderate mud)",
        r"$\alpha_{\min} = 0.04$ (deep mud)",
    ]
    colors = ["#377eb8", "#984ea3", "#d95f02", "#e41a1c"]

    results = []
    for a_min in alpha_mins:
        pb, meta = make_terrain_problem(alpha_min=a_min)
        res = navigate_robot_dt(
            pb,
            start=meta["start"],
            goal_sdf=meta["goal_sdf"],
            n_walks=2048,
            seed=12,
        )
        p = res["path"]
        seg_len = np.linalg.norm(np.diff(p, axis=0), axis=1)
        mid_pts = 0.5 * (p[:-1] + p[1:])
        alpha_mid = meta["alpha_fn"](mid_pts)
        geom_len = float(np.sum(seg_len))
        effort_cost = float(np.sum(seg_len / alpha_mid))
        min_alpha_crossed = float(np.min(meta["alpha_fn"](p)))
        results.append((a_min, meta, res, geom_len, effort_cost, min_alpha_crossed))
        print(
            f"  alpha_min={a_min:.2f} -> status={res['status']}, steps={res['steps']}, "
            f"length={geom_len:.3f}, effort={effort_cost:.3f}, min_alpha_path={min_alpha_crossed:.3f}, "
            f"time={res['time']:.2f}s"
        )

    # --- Plot N2 ---
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.4, 4.8))

    # Left panel: Terrain map alpha(x) for alpha_min=0.04 + trajectories
    _, meta_bg, _, _, _, _ = results[-1]
    grid = np.linspace(0.01, 0.99, 140)
    GX, GY = np.meshgrid(grid, grid)
    pts_grid = np.stack([GX.ravel(), GY.ravel()], axis=-1)
    A_grid = meta_bg["alpha_fn"](pts_grid).reshape(GX.shape)

    im = ax0.contourf(GX, GY, A_grid, levels=20, cmap="YlOrBr_r", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax0, label=r"Terrain conductivity $\alpha(x)$")

    gc = meta_bg["goal_center"]
    ax0.add_patch(
        plt.Circle(gc, meta_bg["goal_radius"], facecolor="#2ca02c", edgecolor="black", zorder=4, label="Goal ($u=0$)")
    )
    ax0.scatter(*meta_bg["start"], color="gold", edgecolor="black", s=80, zorder=5, label="Start $x_0$")

    for (a_min, _, res, _, _, _), lbl, col in zip(results, labels, colors):
        p = res["path"]
        ax0.plot(p[:, 0], p[:, 1], lw=2.4, color=col, label=f"{lbl} [{res['steps']} steps]", zorder=4)

    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1)
    ax0.set_aspect("equal")
    ax0.set_xlabel("$x_1$")
    ax0.set_ylabel("$x_2$")
    ax0.set_title(r"N2: Soft Obstacle Avoidance via Variable $\alpha(x)$")
    ax0.legend(loc="upper left", fontsize=8.0)

    # Right panel: Geometric path length vs. traversal effort (integral ds / alpha)
    x_idx = np.arange(len(alpha_mins))
    width = 0.35
    geom_lens = [r[3] for r in results]
    efforts = [r[4] for r in results]

    b1 = ax1.bar(x_idx - width / 2, geom_lens, width, label=r"Geometric length $\int ds$", color="#4daf4a")
    b2 = ax1.bar(x_idx + width / 2, efforts, width, label=r"Traversal effort $\int ds / \alpha(x)$", color="#e41a1c")
    for bar in list(b1) + list(b2):
        h_val = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h_val + 0.05, f"{h_val:.2f}", ha="center", fontsize=8.5)

    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([f"$\\alpha_{{\\min}}={a:.2f}$" for a in alpha_mins])
    ax1.set_ylabel("Path cost")
    ax1.set_ylim(0, max(efforts) * 1.22)
    ax1.set_title("Detour vs. Traversal Effort Trade-off")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5)

    plt.tight_layout()
    out_path = fig_dir / "n2_variable_terrain.png"
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    run_experiment_n2(ROOT / "figures/C")
