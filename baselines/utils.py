"""Outils communs de la piste A : chronomètre, erreurs, sauvegarde, projection sur le bord."""
import os
import sys
import time
import argparse

import numpy as np

BASELINES_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASELINES_DIR)
RESULTS_DIR = os.path.join(BASELINES_DIR, "results")
FIG_DIR = os.path.join(ROOT_DIR, "figures", "A")          # figures de la piste A
STYLE_FILE = os.path.join(ROOT_DIR, "figures", "style.mplstyle")   # style commun, s'il existe

# Pour pouvoir importer wos.core (commun) depuis baselines/.
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


# ---------------------------------------------------------------- chronomètre
class timer:
    """Gestionnaire de contexte : `with timer() as t: ...` puis `t.elapsed` (secondes)."""

    def __enter__(self):
        self._t0 = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self._t0
        return False


# ---------------------------------------------------------------- erreurs
def rmse(est, ref):
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    return float(np.sqrt(np.mean((est - ref) ** 2)))


def max_err(est, ref):
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    return float(np.max(np.abs(est - ref)))


def ci95(std, n):
    """Demi-largeur de l'intervalle de confiance à 95 % de la moyenne de n tirages."""
    return 1.96 * np.asarray(std, float) / np.sqrt(n)


# ---------------------------------------------------------------- sauvegarde
def save_results(name, **arrays):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name if name.endswith(".npz") else name + ".npz")
    np.savez(path, **arrays)
    print(f"[save] {path}")
    return path


def load_results(name):
    path = os.path.join(RESULTS_DIR, name if name.endswith(".npz") else name + ".npz")
    return dict(np.load(path, allow_pickle=True))


# ---------------------------------------------------------------- géométrie
def grad_sdf(sdf, x, delta=1e-6):
    """Gradient de la SDF par différences centrées. x : (M, 2) -> (M, 2)."""
    x = np.asarray(x, float)
    ex = np.array([delta, 0.0])
    ey = np.array([0.0, delta])
    gx = (sdf(x + ex) - sdf(x - ex)) / (2 * delta)
    gy = (sdf(x + ey) - sdf(x - ey)) / (2 * delta)
    return np.stack([gx, gy], axis=1)


def closest_point(sdf, x, delta=1e-6):
    """Point du bord le plus proche : p = x - sdf(x) * grad sdf(x).

    Exact pour une vraie SDF ; pour une union/différence faite avec min/max,
    exact près du bord, ce qui suffit ici (on ne projette que des points à
    distance O(h) ou O(eps) du bord).
    """
    x = np.asarray(x, float)
    if x.shape[0] == 0:
        return x.copy()
    d = sdf(x)
    gr = grad_sdf(sdf, x, delta)
    # Normalisation : protège contre les plis de min/max où |grad| != 1.
    nrm = np.linalg.norm(gr, axis=1, keepdims=True)
    gr = gr / np.where(nrm > 0, nrm, 1.0)
    return x - d[:, None] * gr


# ---------------------------------------------------------------- champs du Problem
_DEFAULTS = {"f": 0.0, "g": 0.0, "alpha": 1.0, "sigma": 0.0, "lap_alpha": 0.0}


def field_eval(problem, name, x):
    """Évalue problem.<name>(x) ; un champ None (convention de wos/core.py) prend sa valeur par défaut :
    alpha = 1, sigma = f = lap_alpha = 0, grad_alpha = 0 (forme (M, 2)). Un scalaire est accepté aussi."""
    v = getattr(problem, name, None)
    x = np.asarray(x, float)
    if name == "grad_alpha":
        return np.zeros((len(x), 2)) if v is None else np.asarray(v(x), float)
    if v is None:
        return np.full(len(x), _DEFAULTS[name])
    if not callable(v):
        return np.full(len(x), float(v))
    return np.asarray(v(x), float)


# ---------------------------------------------------------------- WoS
def _wrap_result(r, n_walks):
    """WoSResult de B -> dict au format de solve_em (std = écart-type d'une marche)."""
    return dict(mean=np.asarray(r.value), std=np.asarray(r.stderr) * np.sqrt(n_walks),
                mean_steps=np.asarray(r.steps), n_truncated=int(r.info.get("capped", 0)),
                sigma_bar=float(r.info.get("sigma_bar", np.nan)))


def get_wos_solver(variable_alpha=False):
    """Renvoie solve_wos(problem, points, n_walks, eps, rng) -> dict(mean, std, mean_steps, n_truncated).

    alpha constant  : wos.core_ext.solve (B, s'appuie sur wos/core.py), sinon wos_ref.py.
    alpha variable  : repro.delta_tracking.solve_dt (B), sinon None.
    """
    if variable_alpha:
        try:
            from repro.delta_tracking import solve_dt
        except ImportError:
            return None
        return lambda p, pts, N, eps, rng: _wrap_result(solve_dt(p, pts, n_walks=N, eps=eps, rng=rng), N)
    try:
        from wos.core_ext import solve
    except ImportError:
        from wos_ref import solve_wos
        return solve_wos
    return lambda p, pts, N, eps, rng: _wrap_result(solve(p, pts, n_walks=N, eps=eps, rng=rng), N)


# ---------------------------------------------------------------- scripts
def parse_cli(description=""):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--plot-only", action="store_true", help="Refaire seulement la figure depuis results/.")
    return p.parse_args()


def apply_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = STYLE_FILE
    if os.path.exists(style):
        plt.style.use(style)
    return plt


def save_fig(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name if name.endswith(".pdf") else name + ".pdf")
    fig.savefig(path, bbox_inches="tight")
    print(f"[fig] {path}")
    return path
