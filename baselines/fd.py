"""Solveur différences finies pour -div(alpha grad u) + sigma u = f, u = g au bord.

Schéma à 5 points, alpha évalué aux milieux des arêtes, bord en escalier :
un voisin extérieur v d'un nœud intérieur reçoit la valeur g(point du bord le
plus proche de v). Convention de grille : indexing="ij", U[i, j] <-> (xs[i], ys[j]).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import RegularGridInterpolator

from utils import closest_point, field_eval

DIRECTIONS = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def make_grid(n, bbox):
    """n points par axe sur bbox = (xmin, xmax, ymin, ymax). Renvoie X, Y (n, n) et h."""
    xmin, xmax, ymin, ymax = bbox
    xs = np.linspace(xmin, xmax, n)
    ys = np.linspace(ymin, ymax, n)
    h = xs[1] - xs[0]
    if not np.isclose(h, ys[1] - ys[0]):
        raise ValueError("make_grid attend une boîte carrée (même pas h sur les deux axes).")
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return X, Y, h


def build_system(problem, X, Y, h):
    """Assemble A (csr, K x K), b (K,), idx (n, n) avec -1 hors du domaine."""
    n = X.shape[0]
    flat = np.stack([X.ravel(), Y.ravel()], axis=1)

    # 1. Classer : intérieur strict ; les nœuds du bord du tableau sont forcés extérieurs.
    inside = (problem.sdf(flat) < 0).reshape(n, n)
    inside[0, :] = inside[-1, :] = inside[:, 0] = inside[:, -1] = False

    # 2. Numéroter.
    idx = -np.ones((n, n), dtype=np.int64)
    I, J = np.nonzero(inside)
    K = len(I)
    idx[I, J] = np.arange(K)
    P = np.stack([X[I, J], Y[I, J]], axis=1)
    k = np.arange(K)

    # 3. Listes et second membre.
    rows, cols, vals = [], [], []
    b = np.asarray(field_eval(problem, "f", P), float).copy()
    diag = np.zeros(K)

    # 4. Les 4 directions.
    for di, dj in DIRECTIONS:
        d = np.array([di, dj], float)
        a = field_eval(problem, "alpha", P + 0.5 * h * d) / h ** 2
        diag += a
        nb = idx[I + di, J + dj]
        inn = nb >= 0
        rows.append(k[inn]); cols.append(nb[inn]); vals.append(-a[inn])
        out = ~inn
        if np.any(out):
            Q = P[out] + h * d
            b[out] += a[out] * field_eval(problem, "g", closest_point(problem.sdf, Q))

    # 5. Absorption + diagonale.
    diag += field_eval(problem, "sigma", P)
    rows.append(k); cols.append(k); vals.append(diag)

    # 6. Assemblage (les doublons sont sommés).
    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(K, K)).tocsr()
    return A, b, idx


def solve_fd(problem, n, bbox=None):
    """Résout sur une grille n x n. Renvoie U (n, n) et grid (dict xs, ys, X, Y, h, idx).

    Les nœuds extérieurs sont remplis avec g(point du bord le plus proche) pour
    que l'interpolation près du bord reste définie.
    """
    bbox = problem.bbox if bbox is None else bbox
    X, Y, h = make_grid(n, bbox)
    A, b, idx = build_system(problem, X, Y, h)
    sol = spla.spsolve(A.tocsc(), b)

    U = np.empty((n, n))
    inside = idx >= 0
    U[inside] = sol[idx[inside]]
    Pout = np.stack([X[~inside], Y[~inside]], axis=1)
    U[~inside] = field_eval(problem, "g", closest_point(problem.sdf, Pout))

    grid = dict(xs=X[:, 0].copy(), ys=Y[0, :].copy(), X=X, Y=Y, h=h, idx=idx)
    return U, grid


def _interp(V, grid, points):
    f = RegularGridInterpolator((grid["xs"], grid["ys"]), V, method="linear",
                                bounds_error=False, fill_value=None)
    return f(np.asarray(points, float))


def evaluate(U, grid, points):
    """Interpolation bilinéaire de U en des points (M, 2) -> (M,)."""
    return _interp(U, grid, points)


def gradient(U, grid, points):
    """Gradient de u (différences centrées sur la grille, puis interpolé). -> (M, 2)."""
    Ux, Uy = np.gradient(U, grid["h"], grid["h"])
    return np.stack([_interp(Ux, grid, points), _interp(Uy, grid, points)], axis=1)
