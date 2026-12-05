"""WoS de référence, PROVISOIRE : remplacé par wos/core.py dès qu'il existe (voir utils.get_wos_solver).

Ne traite que alpha = 1 et sigma = 0 : -Δu = f, u = g au bord.
Terme source : à chaque pas, on ajoute |B|-pondération r^2/4 * f(y), avec y tiré
selon la fonction de Green de la boule (rayon r s, s = sqrt(U1 U2), angle uniforme).
Même format de sortie que solve_em.
"""
import numpy as np

from utils import closest_point, field_eval


def _run_batch(problem, X0, eps, rng, max_steps, with_source):
    B = len(X0)
    S = np.zeros(B)
    steps = np.zeros(B, dtype=np.int64)
    ids = np.arange(B)
    X = X0.copy()
    for _ in range(max_steps):
        r = -problem.sdf(X)
        stop = r < eps
        if np.any(stop):
            S[ids[stop]] += field_eval(problem, "g", closest_point(problem.sdf, X[stop]))
            keep = ~stop
            ids, X, r = ids[keep], X[keep], r[keep]
        if len(ids) == 0:
            break
        if with_source:
            s = r * np.sqrt(rng.random(len(ids)) * rng.random(len(ids)))
            th = rng.uniform(0, 2 * np.pi, len(ids))
            Y = X + s[:, None] * np.stack([np.cos(th), np.sin(th)], 1)
            S[ids] += r ** 2 / 4 * field_eval(problem, "f", Y)
        th = rng.uniform(0, 2 * np.pi, len(ids))
        X = X + r[:, None] * np.stack([np.cos(th), np.sin(th)], 1)
        steps[ids] += 1
    n_trunc = len(ids)
    if n_trunc:
        S[ids] += field_eval(problem, "g", closest_point(problem.sdf, X))
    return S, steps, n_trunc


def solve_wos(problem, points, n_walks, eps, rng, max_steps=10_000, batch_size=1_000_000):
    points = np.atleast_2d(np.asarray(points, float))
    M, N = len(points), int(n_walks)
    # Le terme source n'est simulé que si f n'est pas identiquement nul aux points de départ.
    with_source = bool(np.any(field_eval(problem, "f", points) != 0))
    s1 = np.zeros(M); s2 = np.zeros(M); st = np.zeros(M); n_trunc = 0
    wpc = min(N, batch_size)
    ppc = max(1, batch_size // N)
    for p0 in range(0, M, ppc):
        p1 = min(M, p0 + ppc)
        for w0 in range(0, N, wpc):
            nw = min(wpc, N - w0)
            S, steps, nt = _run_batch(problem, np.repeat(points[p0:p1], nw, axis=0),
                                      eps, rng, max_steps, with_source)
            S = S.reshape(p1 - p0, nw)
            s1[p0:p1] += S.sum(1); s2[p0:p1] += (S ** 2).sum(1)
            st[p0:p1] += steps.reshape(p1 - p0, nw).sum(1)
            n_trunc += nt
    mean = s1 / N
    var = np.maximum(s2 - N * mean ** 2, 0.0) / max(N - 1, 1)
    return dict(mean=mean, std=np.sqrt(var), mean_steps=st / N, n_truncated=int(n_trunc))
