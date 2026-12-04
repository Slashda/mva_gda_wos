"""Tests de validation de fd.py. Lancer : pytest baselines/test_fd.py  ou  python baselines/test_fd.py"""
import numpy as np

from fd import solve_fd, evaluate, gradient
from problems import plate, harmonic_disk, heated_disk, get_stratified
from utils import max_err

NS = [17, 33, 65, 129, 257]


def _slope(ns, errs):
    """Pente de log(err) contre log(h), h ~ 1/(n-1)."""
    h = 1.0 / (np.asarray(ns) - 1)
    return np.polyfit(np.log(h), np.log(errs), 1)[0]


def _errors(problem, ns, region=None):
    errs = []
    for n in ns:
        U, g = solve_fd(problem, n)
        m = g["idx"] >= 0
        if region is not None:
            lo, hi = region
            tol = 1e-12
            m &= (g["X"] >= lo - tol) & (g["X"] <= hi + tol) & (g["Y"] >= lo - tol) & (g["Y"] <= hi + tol)
        P = np.stack([g["X"][m], g["Y"][m]], axis=1)
        errs.append(max_err(U[m], problem.exact(P)))
    return np.array(errs)


def test_symmetry_center_25():
    for n in [17, 33, 65, 129]:
        U, g = solve_fd(plate(), n)
        assert abs(U[n // 2, n // 2] - 25.0) < 1e-8, (n, U[n // 2, n // 2])


def test_convergence_square():
    errs = _errors(plate(), NS, region=(0.2, 0.8))
    s = _slope(NS, errs)
    print(f"plaque : erreurs {errs}, pente {s:.2f}")
    assert 1.8 < s < 2.2


def test_curved_boundary():
    errs = _errors(harmonic_disk(), NS)
    s = _slope(NS, errs)
    print(f"disque harmonique : erreurs {errs}, pente {s:.2f}")
    assert 0.3 < s < 1.5          # escalier : bien moins que 2
    assert errs[-1] < errs[0]


def test_source_heated_disk():
    vals = []
    for n in [17, 33, 65, 129, 257]:
        U, g = solve_fd(heated_disk(), n)
        vals.append(U[n // 2, n // 2])
    err = np.abs(np.array(vals) - 0.25)
    print(f"disque chauffé : centre {vals}")
    assert err[-1] < 5e-3 and err[-1] < err[0]


def test_variable_alpha():
    errs = _errors(get_stratified(0.5, 2), NS)
    s = _slope(NS, errs)
    print(f"stratifié : erreurs {errs}, pente {s:.2f}")
    assert 1.8 < s < 2.2


def test_evaluate_and_gradient():
    p = plate()
    U, g = solve_fd(p, 129)
    pts = np.array([[0.3, 0.4], [0.5, 0.5], [0.7, 0.6]])
    assert max_err(evaluate(U, g, pts), p.exact(pts)) < 0.05
    # gradient comparé à des différences finies sur la solution exacte
    d = 1e-5
    ref = np.stack([(p.exact(pts + [d, 0]) - p.exact(pts - [d, 0])) / (2 * d),
                    (p.exact(pts + [0, d]) - p.exact(pts - [0, d])) / (2 * d)], 1)
    assert max_err(gradient(U, g, pts), ref) < 0.5   # |grad u| ~ 50 ici


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"OK  {name}")
