"""Marche d'Euler-Maruyama (Feynman-Kac) pour -div(alpha grad u) + sigma u = f, u = g au bord.

Pas : X <- X + grad alpha(X) h + sqrt(2 alpha(X) h) xi, xi ~ N(0, I_2).
Le générateur est alpha Δ + grad alpha · grad = div(alpha grad .), donc
u(x) = E[ ∫ w f dt + w(τ) g(X_τ) ], avec w = exp(-∫ sigma dt).
"""
import numpy as np

from utils import closest_point, field_eval


def _run_batch(problem, X0, h, rng, max_steps):
    """Simule une marche par ligne de X0 (B, 2). Renvoie scores (B,), pas (B,), nb tronquées."""
    B = len(X0)
    S = np.zeros(B)
    steps = np.zeros(B, dtype=np.int64)
    # On garde des tableaux compacts des marches vivantes (plus rapide que flatnonzero à chaque pas).
    ids = np.arange(B)
    X = X0.copy()
    w = np.ones(B)
    sq = np.sqrt(2.0 * h)

    for _ in range(max_steps):
        if len(ids) == 0:
            break
        S[ids] += w * field_eval(problem, "f", X) * h
        w *= np.exp(-field_eval(problem, "sigma", X) * h)
        xi = rng.standard_normal((len(ids), 2))
        Xn = X + field_eval(problem, "grad_alpha", X) * h + (sq * np.sqrt(field_eval(problem, "alpha", X)))[:, None] * xi
        steps[ids] += 1

        out = problem.sdf(Xn) >= 0
        if np.any(out):
            S[ids[out]] += w[out] * field_eval(problem, "g", closest_point(problem.sdf, Xn[out]))
            keep = ~out
            ids, X, w = ids[keep], Xn[keep], w[keep]
        else:
            X = Xn

    n_trunc = len(ids)
    if n_trunc:  # marches tronquées : on projette et on ajoute g quand même
        S[ids] += w * field_eval(problem, "g", closest_point(problem.sdf, X))
    return S, steps, n_trunc


def solve_em(problem, points, n_walks, h, rng, max_steps=None, batch_size=1_000_000):
    """Estime u aux points (M, 2) avec n_walks marches par point et un pas de temps h.

    Renvoie dict(mean (M,), std (M,), mean_steps (M,), n_truncated int).
    Les marches sont traitées par paquets d'au plus batch_size (mémoire).
    """
    points = np.atleast_2d(np.asarray(points, float))
    M, N = len(points), int(n_walks)
    if max_steps is None:
        max_steps = int(np.ceil(20.0 / h))

    s1 = np.zeros(M); s2 = np.zeros(M); st = np.zeros(M)
    n_trunc = 0
    # Paquets : quelques points entiers, ou des tranches de marches pour un seul point.
    walks_per_chunk = min(N, batch_size)
    pts_per_chunk = max(1, batch_size // N)
    for p0 in range(0, M, pts_per_chunk):
        p1 = min(M, p0 + pts_per_chunk)
        for w0 in range(0, N, walks_per_chunk):
            nw = min(walks_per_chunk, N - w0)
            X0 = np.repeat(points[p0:p1], nw, axis=0)
            S, steps, nt = _run_batch(problem, X0, h, rng, max_steps)
            S = S.reshape(p1 - p0, nw)
            s1[p0:p1] += S.sum(1)
            s2[p0:p1] += (S ** 2).sum(1)
            st[p0:p1] += steps.reshape(p1 - p0, nw).sum(1)
            n_trunc += nt

    mean = s1 / N
    var = np.maximum(s2 - N * mean ** 2, 0.0) / max(N - 1, 1)
    return dict(mean=mean, std=np.sqrt(var), mean_steps=st / N, n_truncated=int(n_trunc))
