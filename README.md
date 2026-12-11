# Grid-free Monte Carlo for PDEs: context, reproduction and limits

Group project for the *Geometric Data Analysis* course of the MVA master (ENS Paris-Saclay, 2025–2026), by **Rayan El Abed**, **Tristan Destruhaut** and **Quentin Rapaille**.

We study two papers on walk on spheres (WoS), a Monte Carlo method that solves elliptic PDEs at single points, without a mesh and without a global linear system:

- R. Sawhney and K. Crane, *Monte Carlo Geometry Processing: A Grid-Free Approach to PDE-Based Methods on Volumetric Domains*, ACM TOG (SIGGRAPH) 2020.
- R. Sawhney, D. Seyb, W. Jarosz and K. Crane, *Grid-Free Monte Carlo for PDEs with Spatially Varying Coefficients*, ACM TOG (SIGGRAPH) 2022.

All the code is written from scratch in Python and NumPy, for 2D domains, on CPU. The project is split into three tracks that share one WoS core:

| Track | Author | Folder | Question |
|---|---|---|---|
| A. Baselines | Quentin Rapaille | `baselines/` | Against a finite-difference solver (FD) and an Euler–Maruyama walk: when is WoS worth it in 2D? |
| B. Reproduction | Tristan Destruhaut | `repro/`, `B_*.ipynb` | Do the laws of both papers hold, including in harder settings than the papers? |
| C. Application | Rayan El Abed | `navigation/`, `wos/core.py` | Can WoS gradients drive a robot through a harmonic potential, in which domains does it beat a grid, and where does it fail? |

## Repository layout

```
wos/                  shared WoS code
  core.py             Problem, SDFs and CSG, solve_wos, estimate_gradient with control variate (written by C)
  core_ext.py         solve(): screened Poisson, step counts, standard errors, gradient with control variates
  geometry.py         SDFs as functions (disk, box, polygon, comb, corridor, ...)
  kernels.py          Green's functions and exact samplers (harmonic and screened)
  problems.py         problems with an exact solution (Laplace, screened Poisson, layered material)
  plotting.py         shared plotting style
baselines/            track A
  fd.py               5-point FD for -div(alpha grad u) + sigma u = f, staircase boundary, sparse direct solve
  em_walk.py          Euler-Maruyama walk (Feynman-Kac) with drift grad(alpha), absorption and source
  problems.py         heated plate (Fourier series), heated disk, comb, layered square
  utils.py            timing, errors, results I/O; picks the WoS solvers of tracks B and C
  wos_ref.py          early standalone WoS (alpha = 1), now only a fallback
  exp_sanity.py, exp_c1.py ... exp_c4.py, fig_setups.py   experiments and figures
  test_fd.py, test_em.py                                   tests of the two baselines
repro/                track B
  delta_tracking.py   WoS for variable coefficients (Girsanov transform, delta tracking, weight windows)
  problems.py         layered material and manufactured problems with variable alpha, sigma, f
  scenes.py           capsule geometry (k-d tree + Numba), multichannel WoS renderer, 2D and 3D
  paper_scenes.py     procedural rebuilds of the scenes of the papers (their data are not public)
  tools/              generators of the two notebooks
navigation/           track C
  harmonic_nav.py     room and corridor problems, WoS navigation loop, experiments N1 and N3
  domain_scaling.py   room padded to [0, L]^2, WoS planner versus a uniform FD solve, experiment N1 bis
  terrain_nav.py      Gaussian low-conductivity patch, navigation with delta tracking, experiment N2
tests/                tests of the shared code and of track B
figures/A, B, C       figures of each track
B_reproduction_TP.ipynb   track B: experiments R1-R5
B_cas_concrets_TP.ipynb   track B: rebuilt figures of the papers
```

## Installation

With [uv](https://docs.astral.sh/uv/) (uses `pyproject.toml` and `uv.lock`):

```bash
uv sync
```

Or with pip:

```bash
pip install -r requirements.txt -r repro/requirements.txt
```

The root `requirements.txt` covers the shared code, tracks A and C and the tests (NumPy, SciPy, Matplotlib, pytest). `repro/requirements.txt` adds what track B needs: Jupyter and pandas for the notebooks, and Numba, which speeds up the distance queries of `repro/scenes.py` by a factor of 10 to 100 (a pure NumPy fallback is used without it).

All commands below are run from the root of the repository.

## Quick start

```python
from wos import core, geometry as geo
from wos.core_ext import Problem, solve

# Laplace equation in the unit square, with u = x on the boundary (exact solution u = x)
pb = Problem(sdf=geo.box(), g=lambda x: x[:, 0], exact=lambda x: x[:, 0])

core.solve_wos(pb, [[0.3, 0.5]], n_walks=4096)          # shared solver
r = solve(pb, [[0.3, 0.5]], n_walks=4096)               # same estimate, plus diagnostics
print(r.value, r.stderr, r.steps)
```

Conventions: the PDE is `-div(alpha grad u) + sigma u = f` in the domain, `u = g` on its boundary. Points are `(N, 2)` arrays, and SDFs are negative inside the domain. Variable coefficients go through `repro.delta_tracking.solve_dt`, with the same `Problem`. More details are in [`wos/README.md`](wos/README.md).

## Reproducing the experiments

### Track A: baselines

Each script writes its raw results to `baselines/results/` (not tracked) and its figure to `figures/A/`. The option `--plot-only` redraws a figure without recomputing it.

```bash
python baselines/exp_sanity.py
python baselines/exp_c1.py
python baselines/exp_c2.py
python baselines/exp_c3.py
python baselines/exp_c4.py
python baselines/fig_setups.py
```

- `exp_sanity.py`: WoS and FD on the heated plate, against its exact Fourier solution.
- `exp_c1.py`: error versus time for FD, Euler–Maruyama and WoS with delta tracking, on the layered square and on a disk with variable alpha. It also gives the number of query points above which FD becomes cheaper.
- `exp_c2.py`: FD on a comb whose teeth are thinner than the grid step, against a WoS reference.
- `exp_c3.py`: bias versus number of steps per walk, Euler–Maruyama against WoS, on the heated disk.
- `exp_c4.py`: navigation in the corridors of N3 with an FD gradient instead of the WoS gradient.
- `fig_setups.py`: figure of the four test problems.

More details (in French) are in [`baselines/README.md`](baselines/README.md).

### Track B: reproduction

Both notebooks are self-contained and write their figures to `figures/B/`:

```bash
jupyter nbconvert --to notebook --execute --inplace B_reproduction_TP.ipynb
jupyter nbconvert --to notebook --execute --inplace B_cas_concrets_TP.ipynb
```

- `B_reproduction_TP.ipynb` covers the estimators of both papers and the experiments R1–R5:
  - R1: convergence in N^(-1/2);
  - R2: bias and cost versus the width ε of the stopping shell;
  - R3: control variates for the gradient;
  - R4: delta tracking at high contrast;
  - R5: weight windows.
- `B_cas_concrets_TP.ipynb` rebuilds the settings of the figures of the papers on procedural scenes. It covers Fig. 13, 14, 16 and 18 of the 2020 paper and Fig. 5, 17 and 20 of the 2022 paper.

The notebooks are generated by `repro/tools/build_notebook.py` and `repro/tools/build_notebook_cases.py`.

### Track C: harmonic navigation

The robot follows the normalized gradient of a harmonic potential, equal to 0 at the goal and 1 on the walls and obstacles. At each step, the gradient is estimated by WoS at the robot position only, without solving on a grid. Each script writes its figure to `figures/C/`:

```bash
python -m navigation.harmonic_nav
python -m navigation.domain_scaling
python navigation/terrain_nav.py
```

- `harmonic_nav.py` runs two experiments:
  - N1: room with three obstacles, for walk budgets from 1024 to 32 768 per step;
  - N3: narrow corridors of width 0.11 to 0.36, with the signal-to-noise ratio of the gradient and the success rate over 12 trials.
- `domain_scaling.py` (N1 bis): the same room with its walls pushed out to [0, L]², L = 1 to 16, WoS planner against a uniform FD solve.
- `terrain_nav.py` (N2): a low-conductivity "mud" patch, crossed with the delta-tracking gradient of track B.

## Tests

```bash
python -m pytest -q tests/ baselines/
```

The 33 tests run in about 25 s. They check four things:
- the shared solver and the extensions of track B agree on problems with an exact solution;
- WoS and delta tracking are unbiased;
- the accelerated distance queries of the scenes are exact near the boundary and conservative elsewhere;
- the FD and Euler–Maruyama baselines converge.

## Main results

**Baselines (A).**
- **On a compact 2D domain, FD is cheaper than WoS.** For a target RMSE of 5×10⁻³ on a disk with variable alpha, FD needs 0.03 s for the whole grid, against about 0.15 s per point for WoS.
- **FD misses details smaller than the grid step.** On the comb, FD returns zero everywhere (error 0.81) until the grid step is smaller than the teeth.
- **WoS needs far fewer steps than Euler–Maruyama.** For a bias of about 5×10⁻³, Euler–Maruyama needs about 950 steps per walk, against about 4 for WoS.
- **In the corridors of N3, the FD gradient succeeds where WoS fails.** The robot reaches the goal down to W = 0.11, as long as about three grid nodes fit across the corridor.

**Reproduction (B).**
- **All five estimators converge as N^(-1/2)**, with fitted slopes between −0.51 and −0.49.
- **Bias and cost follow the papers.** The bias of the ε-shell decreases as ε^1.01, while the cost grows by only 3.3 distance queries per decade of ε.
- **The control variate helps most near the boundary.** It divides the variance of the gradient by 12 on all points, and by 44 for points within 0.05 of the boundary.
- **Delta tracking can fail silently at high contrast.** On a layered material with a large majorant, the true error reaches 750 times the standard error reported by the solver. Weight windows remove the heavy tail of the weights, which cuts the RMSE of a profile from 0.26 to 0.04 for twice the time.

**Navigation (C).**
- **The walk budget decides whether the robot gets through.** With 1024 walks per step, the robot hits a wall. From 8192 walks, it reaches the goal (N1).
- **WoS beats FD in large open domains.** When the room grows from [0, 1]² to [0, 16]², the WoS planner stays under 2.9 s, while the FD solve grows to 31.5 s (N1 bis).
- **The robot goes around low-conductivity terrain.** At α_min = 0.07, it takes a detour and the traversal effort only rises from 0.75 to 1.61 (N2).
- **WoS fails in narrow corridors.** The gradient decays as exp(−πΔx/W) and falls below the Monte Carlo noise. The success rate drops from 100% at W = 0.36 to 0% for W ≤ 0.16 (N3).

| | |
|---|---|
| ![Weight windows](figures/B/B13_R5_weight_windows.png) | ![Narrow corridor](figures/C/n3_corridor_failure.png) |
| Track B: weight windows on the hardest layered material (R5). | Track C: navigation breaks down in narrow corridors (N3). |

## Scope and limitations

The code is 2D except for the frog scene of track B, which is a 3D render. The next-flight variant of the 2022 paper is not implemented. The scenes of the papers (octopus drawing, diffusion curves, CT scan of a frog, Stanford bunny) are not distributed with them. `repro/paper_scenes.py` therefore rebuilds procedural scenes of the same nature and runs the same algorithms on them. These figures can be compared with the papers visually, but not pixel by pixel.
