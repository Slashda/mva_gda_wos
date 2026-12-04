"""Tests de validation de em_walk.py. Lancer : pytest baselines/test_em.py -s  ou  python baselines/test_em.py

Le test de biais à h = 1e-5 est lent : il ne tourne que si EM_SLOW=1.
"""
import os
import dataclasses

import numpy as np

from em_walk import solve_em
from problems import plate, heated_disk, get_stratified
from utils import ci95

SEED = 1234


def test_plate_center():
    rng = np.random.default_rng(SEED)
    N = 100_000
    r = solve_em(plate(), [[0.5, 0.5]], N, 1e-4, rng)
    err, ci = r["mean"][0] - 25.0, ci95(r["std"][0], N)
    print(f"plaque : {r['mean'][0]:.3f} ± {ci:.3f}, pas moyens {r['mean_steps'][0]:.0f}")
    assert abs(err) < 4 * ci + 0.5          # quelques IC + biais de sortie
    assert r["n_truncated"] == 0


def test_heated_disk_time_scale():
    rng = np.random.default_rng(SEED)
    h, N = 1e-4, 20_000
    r = solve_em(heated_disk(), [[0.0, 0.0]], N, h, rng)
    print(f"disque chauffé : {r['mean'][0]:.4f}, pas moyens {r['mean_steps'][0]:.0f} (attendu ~{0.25 / h:.0f})")
    assert abs(r["mean"][0] - 0.25) < 0.01
    assert abs(r["mean_steps"][0] * h - 0.25) < 0.01


def test_bias_decreases():
    rng = np.random.default_rng(SEED)
    hs = [1e-2, 1e-3, 1e-4] + ([1e-5] if os.environ.get("EM_SLOW") else [])
    biases, cis = [], []
    for h in hs:
        N = 20_000
        r = solve_em(heated_disk(), [[0.0, 0.0]], N, h, rng)
        biases.append(r["mean"][0] - 0.25)
        cis.append(ci95(r["std"][0], N))
        print(f"h={h:.0e} : biais {biases[-1]:+.5f} ± {cis[-1]:.5f}")
    assert abs(biases[0]) > abs(biases[-1])
    assert biases[0] > 0                    # hypothèse : sortie détectée en retard -> biais positif


def test_drift_variable_alpha():
    rng = np.random.default_rng(SEED)
    p = get_stratified(0.9, 2)
    pts = np.array([[0.3, 0.5], [0.6, 0.5]])
    ex = p.exact(pts)
    N, h = 20_000, 1e-4
    r = solve_em(p, pts, N, h, rng)
    nodrift = dataclasses.replace(p, grad_alpha=lambda x: np.zeros((len(x), 2)))
    r0 = solve_em(nodrift, pts, N, h, rng)
    e, e0 = np.max(np.abs(r["mean"] - ex)), np.max(np.abs(r0["mean"] - ex))
    print(f"stratifié A=0,9 : erreur avec dérive {e:.4f}, sans dérive {e0:.4f}")
    assert e < 0.02 and e0 > 3 * e


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"OK  {name}")
