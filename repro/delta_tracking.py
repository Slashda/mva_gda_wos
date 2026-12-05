r"""Delta-tracking Walk on Spheres for variable coefficients (Sawhney, Seyb, Jarosz & Crane 2022).

PDE:  div(alpha grad u) - sigma u = -f  in Omega,  u = g on dOmega,  alpha in C^2, alpha > 0.

Transformations (Sec. 4.1)
    1. divide by alpha                     -> Delta u + grad(log alpha).grad u - (sigma/alpha) u = -f/alpha
    2. Girsanov, U = sqrt(alpha) u         -> Delta U - sigma'(x) U = -f'(x),   U = g' on dOmega
           f' = f / sqrt(alpha),  g' = sqrt(alpha) g,
           sigma' = sigma/alpha + 1/2 (Lap alpha / alpha - |grad log alpha|^2 / 2)
    3. null scattering, constant sigma_bar -> Delta U - sigma_bar U = -( f' + (sigma_bar - sigma') U )

Estimator (eq. 28, written in U-space; u(x0) = U(x0)/sqrt(alpha(x0))), ball B(x_k, R), lam = sqrt(sigma_bar) R:
    * x_k in the eps-shell                       : return g'(closest point)
    * with prob. P_B = 1 - 1/I0(lam)  ("collision"): y ~ G^sb/|G^sb|,
          add  w f'(y) / sigma_bar,   w <- w (sigma_bar - sigma'(y)) / sigma_bar,   x_{k+1} = y
    * otherwise                                   : x_{k+1} ~ U(dB),  w unchanged
The estimator is unbiased for *any* sigma_bar > 0; sigma_bar only controls variance and cost.

Options beyond the paper
    * ``source="every_step"``: estimate the known part f' of the volume term at every step with its
      own sample (weight |G^sb| f'(y)) instead of only on collisions -- still unbiased, lower variance
      when sigma_bar is small.
    * ``weight_window=(w_lo, w_hi)``: Russian roulette / splitting on the u-space weight
      w * sqrt(alpha(x_k)/alpha(x0)) (Sec. 5.3, static window [0.5, 1.5] in the paper; splitting with
      Booth's expected-value rule).
    * ``grad=True``: gradient by branching the *first* step only (boundary + volume walks), with
      importance sampling of |grad G| and constant control variates (see :func:`solve_dt`).
"""
from __future__ import annotations

import time

import numpy as np
from scipy import special as sp

from wos import kernels as K
from wos.core_ext import Problem, WoSResult

__all__ = ["sigma_prime", "sigma_prime_bounds", "choose_sigma_bar", "solve_dt", "trace_dt_walk"]


# ============================================================================= transformed coefficients
def sigma_prime(pb: Problem, x):
    """sigma'(x) = sigma/alpha + 1/2 (Lap alpha/alpha - |grad alpha|^2 / (2 alpha^2))   (eq. 21)."""
    a = pb.alpha_(x)
    ga = pb.grad_alpha_(x)
    la = pb.lap_alpha_(x)
    return pb.sigma_(x) / a + 0.5 * (la / a - 0.5 * np.sum(ga * ga, axis=1) / (a * a))


def f_prime(pb: Problem, x):
    return pb.f_(x) / np.sqrt(pb.alpha_(x))


def sigma_prime_bounds(pb: Problem, n: int = 400, rng=None):
    """(min, max) of sigma' over the domain: from ``pb.meta`` if known, else grid + random sampling."""
    if "sigma_prime_bounds" in pb.meta:
        return pb.meta["sigma_prime_bounds"]
    rng = np.random.default_rng(rng)
    x0, x1, y0, y1 = pb.bbox
    X, Y = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    P = np.concatenate([np.stack([X.ravel(), Y.ravel()], 1),
                        np.stack([rng.uniform(x0, x1, n * n), rng.uniform(y0, y1, n * n)], 1)])
    P = P[pb.sdf(P) < 0]
    s = sigma_prime(pb, P)
    return float(s.min()), float(s.max())


def choose_sigma_bar(lo: float, hi: float, rule: str = "paper", floor: float = 1e-6):
    r"""Constant majorant used by delta tracking.

    'paper'    : max - min   (Sec. 5.1; sigma' takes both signs in general)
    'majorant' : max(sigma') (classical volume-rendering choice, needs sigma' >= 0 to keep weights in [0,1])
    'auto'     : max - min(min, 0)  -> 'paper' when min < 0, 'majorant' when sigma' >= 0
    """
    if rule == "paper":
        sb = hi - lo
    elif rule == "majorant":
        sb = hi
    elif rule == "auto":
        sb = hi - min(lo, 0.0)
    else:
        raise ValueError(rule)
    return max(float(sb), floor)


# ============================================================================= core walker
def _dt_walks(pb, x0, origin, n_origin, rng, eps, sbar, source, weight_window, max_steps,
              max_population, roulette=1e-6):
    """Run delta-tracking walks from x0 (M,2). Each walker belongs to ``origin`` (its estimate slot).

    Returns: acc (n_origin,) sum of U-space contributions, queries (n_origin,) number of distance
    queries (cost), and a stats dict.
    """
    M = len(x0)
    acc = np.zeros(n_origin)
    queries = np.zeros(n_origin)
    pos = np.array(x0, float, copy=True)
    w = np.ones(M)
    org = np.asarray(origin).copy()
    has_f = pb.has_source
    sqa0 = np.sqrt(pb.alpha_(x0))            # per walker (children of a split inherit it)
    stats = dict(capped=0, splits=0, kills=0, max_pop=M, collisions=0, boundary_jumps=0)

    for k in range(max_steps):
        if pos.shape[0] == 0:
            break
        d = pb.sdf(pos)
        R = np.abs(d)
        queries += np.bincount(org, minlength=n_origin)
        stop = R < eps
        if np.any(stop):
            xb = pb.closest_(pos[stop], d[stop])
            gval = np.sqrt(pb.alpha_(xb)) * pb.g_(xb)               # g' = sqrt(alpha) g
            acc += np.bincount(org[stop], weights=w[stop] * gval, minlength=n_origin)
            keep = ~stop
            pos, w, org, sqa0, R = pos[keep], w[keep], org[keep], sqa0[keep], R[keep]
            if pos.shape[0] == 0:
                break
        n = pos.shape[0]
        lam = np.sqrt(sbar) * R
        PB = -np.expm1(-lam - np.log(sp.i0e(lam)))                  # 1 - 1/I0(lam) = sbar |G|
        coll = rng.random(n) < PB

        if source == "every_step" and has_f:
            s = K.sample_yukawa_green_radius(rng, lam)
            y = pos + (R * s)[:, None] * K.sample_circle(rng, n)
            acc += np.bincount(org, weights=w * (PB / sbar) * f_prime(pb, y), minlength=n_origin)
            yc = y[coll]
        else:
            ic = np.flatnonzero(coll)
            s = K.sample_yukawa_green_radius(rng, lam[ic])
            yc = pos[ic] + (R[ic] * s)[:, None] * K.sample_circle(rng, ic.size)

        if np.any(coll):
            wc = w[coll]
            if source == "paper" and has_f:
                acc += np.bincount(org[coll], weights=wc * f_prime(pb, yc) / sbar, minlength=n_origin)
            w[coll] = wc * (sbar - sigma_prime(pb, yc)) / sbar
            pos[coll] = yc
        nb = ~coll
        if np.any(nb):
            pos[nb] = pos[nb] + R[nb, None] * K.sample_circle(rng, int(nb.sum()))
        stats["collisions"] += int(coll.sum())
        stats["boundary_jumps"] += int(nb.sum())

        # ---------------------------------------------------------------- population control
        if weight_window is not None:
            lo_w, hi_w = weight_window
            wu = np.abs(w) * np.sqrt(pb.alpha_(pos)) / sqa0          # u-space weight (eq. 28)
            low = wu < lo_w
            if np.any(low):
                surv = rng.random(int(low.sum())) < wu[low] / lo_w
                scale = np.where(surv, lo_w / np.maximum(wu[low], 1e-300), 0.0)
                w[low] *= scale
                stats["kills"] += int((~surv).sum())
            high = wu > hi_w
            if np.any(high) and pos.shape[0] < max_population:
                m = wu[high] / hi_w
                counts = np.ones(pos.shape[0], dtype=np.int64)
                counts[high] = np.floor(m + rng.random(m.size)).astype(np.int64)   # E[count] = m
                w[high] /= m
                stats["splits"] += int(counts[high].sum() - high.sum())
                pos, w, org, sqa0 = (np.repeat(pos, counts, axis=0), np.repeat(w, counts),
                                     np.repeat(org, counts), np.repeat(sqa0, counts))
        else:
            low = np.abs(w) < roulette
            if np.any(low):
                surv = rng.random(int(low.sum())) < np.abs(w[low]) / roulette
                w[low] = np.where(surv, np.sign(w[low]) * roulette, 0.0)
        alive = w != 0
        if not np.all(alive):
            pos, w, org, sqa0 = pos[alive], w[alive], org[alive], sqa0[alive]
        stats["max_pop"] = max(stats["max_pop"], pos.shape[0])
    else:
        stats["capped"] = int(pos.shape[0])   # still alive after max_steps: dropped (biased, reported)
    return acc, queries, stats


# ============================================================================= public solver
def solve_dt(pb: Problem, x, n_walks: int = 1024, eps: float = 1e-4, sigma_bar=None,
             sigma_bar_rule: str = "paper", source: str = "paper", weight_window=None,
             grad: bool = False, control_variates: bool = True, rng=None,
             max_steps: int = 1_000_000, batch_size: int = 1 << 16, max_population_factor: int = 64,
             return_samples: bool = False) -> WoSResult:
    r"""Delta-tracking WoS estimate of u (and grad u) at points x (P, 2).

    Parameters
    ----------
    sigma_bar       : constant of the null-scattering transformation (None -> from sigma' bounds + rule)
    source          : 'paper' (f' added on collisions, eq. 28) or 'every_step' (one extra source sample per step)
    weight_window   : None or (w_lo, w_hi), e.g. (0.5, 1.5) as in Sec. 5.3
    grad            : also estimate grad u. The first step is *branched* into a boundary walk from
                      z ~ U(dB(x0)) and a volume walk from y ~ |grad G0| / (2R/3):
        U(x0)      ~ h(y) G^sb(x0,y) / p(y) + U(z) / I0(lam0)
        grad U(x0) ~ lam0/(R0 I1(lam0)) (U(z) - c) nu_z + (2R0/3) rho(y) (h(y) - c_h) nu_y
      with h(y) = f'(y) + (sb - sigma'(y)) U(y), rho = |grad G^sb|/|grad G^0| <= 1 and leave-one-out
      constants c, c_h (control variates). Then grad u = grad U / sqrt(a) - U grad a / (2 a^{3/2}).
    Returns a :class:`wos.core_ext.WoSResult`; ``steps`` = mean number of distance queries per estimate
    (all branches and split copies included: it is the cost).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(rng)
    x = np.asarray(x, float).reshape(-1, 2)
    P, N = len(x), int(n_walks)
    lo, hi = sigma_prime_bounds(pb)
    sbar = choose_sigma_bar(lo, hi, sigma_bar_rule) if sigma_bar is None else float(sigma_bar)
    vals = np.empty((P, N))
    grads = np.zeros((P, N, 2)) if grad else None
    cost = np.empty((P, N))
    agg = dict(capped=0, splits=0, kills=0, max_pop=0, collisions=0, boundary_jumps=0)

    per = max(1, batch_size // N) if N <= batch_size else 1
    jobs = ([(slice(i, min(i + per, P)), slice(0, N)) for i in range(0, P, per)] if N <= batch_size else
            [(slice(i, i + 1), slice(j, min(j + batch_size, N))) for i in range(P) for j in range(0, N, batch_size)])

    for ps, ws in jobs:
        pts = x[ps]
        nb = ws.stop - ws.start
        x0 = np.repeat(pts, nb, axis=0)
        M = len(x0)
        d0 = pb.sdf(x0)
        R0 = np.abs(d0)
        in_shell = R0 < eps
        if not grad:
            acc, q, st = _dt_walks(pb, x0, np.arange(M), M, rng, eps, sbar, source, weight_window,
                                   max_steps, max_population_factor * M)
            u = acc / np.sqrt(pb.alpha_(x0))
            vals[ps, ws] = u.reshape(len(pts), nb)
            cost[ps, ws] = q.reshape(len(pts), nb)
        else:
            # ---- branched first step: boundary child (origin i) and volume child (origin M + i)
            lam0 = np.sqrt(sbar) * R0
            nu_z = K.sample_circle(rng, M)
            z = x0 + R0[:, None] * nu_z
            sg = np.minimum(K.sample_grad_green_radius(rng, M), 1 - 1e-12)
            nu_y = K.sample_circle(rng, M)
            y = x0 + (R0 * sg)[:, None] * nu_y
            starts = np.concatenate([z, y])
            acc, q, st = _dt_walks(pb, starts, np.arange(2 * M), 2 * M, rng, eps, sbar, source,
                                   weight_window, max_steps, max_population_factor * 2 * M)
            Uz, Uy = acc[:M], acc[M:]
            h = f_prime(pb, y) + (sbar - sigma_prime(pb, y)) * Uy
            # value: volume term importance-sampled with p(y) = |grad G0|/(2R/3) = 3/(4 pi R^2) (1/s - s)
            Gp = K.yukawa_green(sg, lam0) * (4 * np.pi * R0 ** 2 / 3.0) / (1.0 / sg - sg)
            Uval = Gp * h + K.inv_I0(lam0) * Uz
            # gradient
            cb = K.yukawa_boundary_grad_coeff(np.where(in_shell, 1.0, R0), lam0)
            rho = K.yukawa_grad_ratio(sg, lam0)
            Uz2, h2 = Uz.reshape(len(pts), nb), h.reshape(len(pts), nb)
            if control_variates and nb > 1:
                c = ((Uz2.sum(1, keepdims=True) - Uz2) / (nb - 1)).reshape(M)
                ch = ((h2.sum(1, keepdims=True) - h2) / (nb - 1)).reshape(M)
            else:
                c = ch = 0.0
            gU = (cb * (Uz - c))[:, None] * nu_z + ((2 * R0 / 3.0) * rho * (h - ch))[:, None] * nu_y
            a0 = pb.alpha_(x0)
            ga0 = pb.grad_alpha_(x0)
            u = Uval / np.sqrt(a0)
            gu = gU / np.sqrt(a0)[:, None] - (Uval / (2 * a0 ** 1.5))[:, None] * ga0
            # points already in the eps-shell: boundary value, no gradient
            if np.any(in_shell):
                u[in_shell] = pb.boundary_value(x0[in_shell], d0[in_shell])
                gu[in_shell] = np.nan
            vals[ps, ws] = u.reshape(len(pts), nb)
            grads[ps, ws] = gu.reshape(len(pts), nb, 2)
            cost[ps, ws] = (q[:M] + q[M:] + 1).reshape(len(pts), nb)
        for kk in agg:
            agg[kk] = max(agg[kk], st[kk]) if kk == "max_pop" else agg[kk] + st[kk]

    res = WoSResult(value=vals.mean(1), stderr=vals.std(1, ddof=1) / np.sqrt(N) if N > 1 else np.full(P, np.nan),
                    steps=cost.mean(1), time=time.perf_counter() - t0,
                    info=dict(sigma_bar=sbar, sigma_prime_bounds=(lo, hi), eps=eps, n_walks=N,
                              source=source, weight_window=weight_window, **agg))
    if grad:
        res.grad = grads.mean(1)
        res.grad_stderr = grads.std(1, ddof=1) / np.sqrt(N) if N > 1 else None
    if return_samples:
        res.samples = vals
        res.grad_samples = grads
    return res


# ============================================================================= visualisation
def trace_dt_walk(pb: Problem, x0, sigma_bar=None, eps=1e-3, rng=None, max_steps=100_000):
    """One delta-tracking walk. Returns centres (K,2), radii (K,), event type per step
    ('c' collision / 'b' boundary jump) and the U-space weights."""
    rng = np.random.default_rng(rng)
    if sigma_bar is None:
        sigma_bar = choose_sigma_bar(*sigma_prime_bounds(pb))
    p = np.asarray(x0, float).reshape(1, 2)
    C, Rs, ev, ws = [p[0].copy()], [], [], [1.0]
    w = 1.0
    for _ in range(max_steps):
        R = abs(pb.sdf(p)[0])
        Rs.append(R)
        if R < eps:
            break
        lam = np.sqrt(sigma_bar) * R
        if rng.random() < 1 - K.inv_I0(lam):
            s = K.sample_yukawa_green_radius(rng, np.array([lam]))
            p = p + R * s[:, None] * K.sample_circle(rng, 1)
            w *= (sigma_bar - sigma_prime(pb, p)[0]) / sigma_bar
            ev.append("c")
        else:
            p = p + R * K.sample_circle(rng, 1)
            ev.append("b")
        C.append(p[0].copy())
        ws.append(w)
    return np.array(C), np.array(Rs), np.array(ev), np.array(ws)
