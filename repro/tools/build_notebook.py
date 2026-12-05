import nbformat as nbf
from pathlib import Path

ROOT = Path("/Users/tristandestruhaut/Documents/MVA/S1/Geotmetry Data/projet")
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================================
md(r"""
# Piste B — Reproduction : Walk on Spheres à coefficients constants et variables

**Projet GDA — Sawhney & Crane 2020 (*Monte Carlo Geometry Processing*) + Sawhney, Seyb, Jarosz & Crane 2022 (*Grid-Free Monte Carlo for PDEs with Spatially Varying Coefficients*).**

Ce notebook est le TP de la piste B (axe noté : *contenu principal*). Il suit le plan de répartition :

| § | Point du plan | Contenu |
|---|---|---|
| 0 | — | Mise en place, organisation du code, conventions |
| 1 | Théorie — WoS 2020 | Laplace, Poisson, Poisson écranté, gradient, variables de contrôle |
| 2 | Théorie — 2022 | Division par α, Girsanov, σ̄ constant, delta tracking, next-flight, weight windows |
| 3 | Problème de référence | Matériau stratifié α(x) = 1 + A sin(2πkx) et sa solution exacte |
| 4 | **R1** | Convergence en 1/√N |
| 5 | **R2** | Biais et nombre de pas en fonction de ε (loi en O(log 1/ε)) |
| 6 | **R3** | Gain des variables de contrôle sur le gradient |
| 7 | **R4** | Delta tracking quand A → 1 et k augmente |
| 8 | **R5** | Weight windows sur le cas le plus dur de R4 |
| 9 | Bilan | Chiffres clés pour le rapport (section 4), interface pour A et C |

Chaque expérience suit la même structure : **question → protocole → code → figure → lecture**. Les figures sont sauvegardées dans `figures/B/` (PNG + PDF), avec des légendes en anglais pour le rapport.
""")

md(r"""
## 0. Mise en place

### Organisation du code

```
wos/
  core.py               module COMMUN (C) : Problem, sdf_*, csg_*, closest_boundary_point, solve_wos, estimate_gradient
  core_ext.py           extensions de B : Problem (sous-classe de core.Problem), solve() = WoS Laplace / Poisson /
                        écranté + nombre de pas + gradient + variables de contrôle
  geometry.py           SDF 2D sous forme de fonctions (enveloppes de core.sdf_* / csg_*) + polygone, peigne, couloir
  kernels.py            fonctions de Green / noyaux de Poisson (harmonique et Yukawa) + échantillonneurs exacts
  problems.py           problèmes tests à solution exacte (pour A, B et C)
  plotting.py           style des figures, champs, marches, pentes log-log
repro/                  piste B
  problems.py           matériau stratifié (référence), solution manufacturée α, σ, f variables
  delta_tracking.py     solve_dt() : WoS delta tracking à α variable, weight windows, gradient
tests/                  tests unitaires (python -m pytest -q tests/), dont test_interop.py : core.py <-> core_ext.py
```

### Conventions (à garder lors de la mise en commun)

* **EDP** (convention de l'article 2022, éq. 1, sans dérive, la même que `wos/core.py`) : $\nabla\cdot(\alpha\nabla u) - \sigma u = -f$ dans $\Omega$, $u = g$ sur $\partial\Omega$. Attention : l'article 2020 écrit $\Delta u = f$ (signe opposé).
* **SDF** : `sdf(x)` avec `x` de forme `(N, 2)`, négative à l'intérieur. Tous les champs (`alpha`, `f`, `g`, …) sont des fonctions vectorisées `(N,2) -> (N,)`, ou un scalaire, ou `None`.
* **Interface** : le `Problem` commun de `wos/core.py`, `Problem(sdf, g, f, alpha, grad_alpha, lap_alpha, sigma, exact)`. `wos.core_ext.Problem` en hérite et ajoute quelques champs optionnels (`exact_grad`, `bbox`, `name`, `closest`, `meta`) : un problème de B se passe tel quel à `wos.core.solve_wos`.
* Les marches sont vectorisées par lots (`batch_size`) : toutes les marches vivantes avancent d'un pas à chaque itération NumPy.
""")

code(r"""
import time, numpy as np, pandas as pd, matplotlib.pyplot as plt
from wos import geometry as geo, kernels as K, problems as TP
from wos.core_ext import Problem, solve, trace_walk, grid_points
from wos.plotting import use_style, savefig, plot_field, draw_walk, fit_loglog, ref_slope, SERIES, INK, INK2, DIV
from repro.problems import layered_material, manufactured_variable, checker_material
from repro.delta_tracking import solve_dt, sigma_prime, sigma_prime_bounds, choose_sigma_bar, trace_dt_walk

use_style()
pd.set_option("display.precision", 4)
SEED = 2026
T_START = time.perf_counter()
RESULTS = {}          # chiffres clés collectés au fil du notebook (bilan au §9)
""")

# =====================================================================================
md(r"""
## 1. Théorie — Walk on Spheres (Sawhney & Crane 2020)

### 1.1 Laplace : propriété de la moyenne et principe de Kakutani

Pour $\Delta u = 0$, $u = g$ sur $\partial\Omega$, la valeur en $x$ est la moyenne de $u$ sur n'importe quelle sphère $\partial B(x,R)\subset\Omega$ :
$$u(x) = \frac{1}{|\partial B(x)|}\int_{\partial B(x)} u(z)\,dz = \mathbb{E}\big[g(W_\tau)\big]\quad\text{(Kakutani)}.$$
Le mouvement brownien issu du centre sort de la boule de façon uniforme, quel que soit le chemin qu'il prend à l'intérieur : on peut donc **sauter directement** sur la sphère. D'où l'estimateur récursif (2020 éq. 5, 2022 éq. 19), avec la plus grande boule vide $R = |\mathrm{sdf}(x_k)|$ :
$$\hat u(x_k) = \begin{cases} g(\bar x_k) & x_k\in\partial\Omega_\varepsilon\\ \hat u(x_{k+1}),\ x_{k+1}\sim\mathcal U(\partial B(x_k)) & \text{sinon.}\end{cases}$$
La seule approximation est la coquille $\partial\Omega_\varepsilon$ : on s'arrête à distance $\varepsilon$ du bord et on lit $g$ au point le plus proche $\bar x_k$. Le nombre de pas est typiquement en $O(\log 1/\varepsilon)$ (Binder & Braverman 2012), ce qu'on vérifie en R2.

Ci-dessous : trois marches dans une salle avec obstacles (géométrie construite par CSG sur des SDF, sans aucun maillage).
""")

code(r"""
room = geo.difference(geo.box((0, 0), (1, 1)), geo.disk((0.35, 0.6), 0.15), geo.disk((0.7, 0.3), 0.12),
                      geo.capsule((0.55, 0.75), (0.9, 0.8), 0.03))
pb_room = Problem(sdf=room, g=lambda x: (x[:, 0] > 0.999).astype(float), name="room")
X, Y, Pg, mask = grid_points(pb_room, 300)

fig, ax = plt.subplots(figsize=(5.2, 5.2))
ax.contourf(X, Y, room(Pg).reshape(X.shape), levels=[-1, 0], colors=["#f3f8fe"])
ax.contour(X, Y, room(Pg).reshape(X.shape), levels=[0], colors=INK, linewidths=1.2)
for i, x0 in enumerate([(0.12, 0.2), (0.5, 0.45), (0.15, 0.85)]):
    C, R = trace_walk(pb_room, x0, eps=1e-3, rng=SEED + i)
    draw_walk(ax, C, R, color=SERIES[i], label=f"walk {i+1}: {len(R)} steps")
ax.set_aspect("equal"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(False)
ax.legend(loc="lower right", fontsize=8)
ax.set_title("Walk on spheres: each step jumps to the largest empty circle")
savefig(fig, "B01_walks"); plt.show()
""")

md(r"""
**Lecture.** Les pas sont grands loin du bord et rétrécissent près du bord : la marche ne fait que quelques dizaines de requêtes de distance, sans grille ni maillage. Le point de départ est un rond, le point d'arrêt (dans la coquille ε) un carré.

### 1.2 Poisson et Poisson écranté

Avec un terme source, la représentation intégrale gagne un terme de volume (2020 éq. 7) :
$$u(x) = \frac{1}{|\partial B|}\int_{\partial B}u + \int_B f(y)\,G(x,y)\,dy,\qquad G(x,y) = \frac{1}{2\pi}\log\frac{R}{|y-x|}\ \text{(boule 2D)}.$$
On estime le terme de volume avec **un échantillon par pas**. Au lieu de l'échantillonnage uniforme de 2020, on échantillonne $y\propto G$ : la densité radiale est $4s\log(1/s)$ ($s=r/R$) et le changement $t=s^2$ donne la densité $-\log t$, qui est la loi d'un **produit de deux uniformes**. D'où $r = R\sqrt{U_1U_2}$ et le poids constant $|G| = R^2/4$ : l'estimateur ne voit plus la singularité logarithmique.

Pour le **Poisson écranté** $\Delta u - \sigma u = -f$ ($\sigma$ constant), $G$ devient le potentiel de Yukawa et la sphère ne contribue plus qu'avec le poids $1/I_0(\sqrt\sigma R)$ :
$$G^\sigma = \frac{1}{2\pi}\Big[K_0(\lambda s) - \frac{K_0(\lambda)}{I_0(\lambda)}I_0(\lambda s)\Big],\qquad |G^\sigma| = \frac{1-1/I_0(\lambda)}{\sigma},\qquad \lambda = \sqrt\sigma R.$$
On garde $y$ tiré selon le noyau harmonique et on corrige par le rapport $G^\sigma/G^0\le 1$ (poids borné). Le poids $1/I_0$ est multiplié le long de la marche, avec une roulette russe sous $10^{-3}$ (sans biais).

Vérification sur deux problèmes à solution exacte : Laplace avec $u=e^x\cos y$, et Poisson écranté ($\sigma=20$) avec $u=\sin\pi x\sin\pi y + x + 2y$.
""")

code(r"""
pbs = [TP.laplace_square(), TP.poisson_square_shifted(sigma=20.0)]
titles = ["Laplace, $u=e^x\\cos y$", "Screened Poisson, $\\sigma=20$"]
fig, axs = plt.subplots(2, 3, figsize=(12, 7.2))
rows = []
for r_, (pb, ttl) in enumerate(zip(pbs, titles)):
    X, Y, Pg, mask = grid_points(pb, 48, bbox=(0.005, 0.995, 0.005, 0.995))
    res = solve(pb, Pg, n_walks=256, eps=1e-4, rng=SEED)
    ex = pb.exact(Pg)
    plot_field(axs[r_, 0], X, Y, ex, label="u"); axs[r_, 0].set_title(ttl + " — exact")
    plot_field(axs[r_, 1], X, Y, res.value, vmin=ex.min(), vmax=ex.max(), label="u"); axs[r_, 1].set_title("WoS, 256 walks / point")
    plot_field(axs[r_, 2], X, Y, res.value - ex, diverging=True, label="error"); axs[r_, 2].set_title("WoS − exact")
    rows.append(dict(problem=pb.name, points=len(Pg), walks_per_point=256, time_s=res.time,
                     mean_steps=res.steps.mean(), rmse=np.sqrt(np.mean((res.value - ex) ** 2)),
                     mean_stderr=res.stderr.mean()))
fig.tight_layout(); savefig(fig, "B02_laplace_poisson_maps"); plt.show()
pd.DataFrame(rows)
""")

md(r"""
**Lecture.** L'erreur est un **bruit blanc spatial**, sans structure : chaque point est estimé indépendamment. Il n'y a pas d'erreur de discrétisation lisse comme en différences finies ou en éléments finis. La RMSE sur la grille coïncide avec l'erreur-type moyenne : pas de biais visible à cette précision.

### 1.3 Gradient et variables de contrôle

En dérivant la représentation intégrale par rapport au centre (2020 éq. 12–14) :
$$\nabla u(x) = \frac{2}{R}\,\mathbb E\big[u(z)\,\nu(z)\big] + \int_B f(y)\,\nabla_x G(x,y)\,dy,\qquad z\sim\mathcal U(\partial B),$$
avec $\nabla_x G = \frac{1}{2\pi}\frac{y-x}{r^2}\big(1-s^2\big)$. Estimer le gradient ne coûte **presque rien de plus** : on réutilise la marche qui donne $u(z)$ et on la multiplie par la normale du premier saut (c'est l'argument de C pour la navigation).

*Choix d'implémentation.* $\nabla G$ se comporte en $1/r$ : avec un $y$ uniforme, la variance est infinie (divergence logarithmique). On échantillonne donc $y\propto|\nabla_x G|$, de densité radiale $\tfrac32(1-s^2)$, inversée en forme fermée par $s = 2\cos\big((\arccos(-u)-2\pi)/3\big)$. Le poids devient $\tfrac{2R}{3}f(y)$, qui est borné. Pour le Poisson écranté : $\tfrac2R\to\frac{\lambda}{R\,I_1(\lambda)}$ sur la sphère, et un rapport $|\nabla G^\sigma|/|\nabla G^0|\le1$ dans le volume.

**Variables de contrôle** (2020 §4.1). Comme $\int_{\partial B}\nu = 0$ et $\int_B\nabla_xG = 0$, on peut soustraire n'importe quelle constante :
$$\widehat{\nabla u} = \tfrac{2}{R}\big(\hat u(z) - c\big)\nu + \tfrac{2R}{3}\big(f(y)-f(x)\big)\nu_y,\qquad \hat u_{\text{CV}} = \hat u - \widehat{\nabla u}_{-i}\cdot(z-x).$$
L'article prend pour $c$ la moyenne courante des marches précédentes. Nous prenons la **moyenne leave-one-out** des autres marches issues du même point : elle est indépendante de la marche $i$, donc l'estimateur reste exactement sans biais, et elle s'implémente en une ligne vectorisée. Le gain est mesuré en R3.
""")

code(r"""
pb = TP.poisson_square_shifted(sigma=0.0)
X, Y, Pg, mask = grid_points(pb, 11, bbox=(0.08, 0.92, 0.08, 0.92))
res = solve(pb, Pg, n_walks=512, grad=True, rng=SEED)
G_ex = pb.exact_grad(Pg)
Xf, Yf, Pf, _ = grid_points(pb, 120)
fig, ax = plt.subplots(figsize=(5.6, 5.2))
plot_field(ax, Xf, Yf, pb.exact(Pf), label="u (exact)")
ax.quiver(Pg[:, 0], Pg[:, 1], G_ex[:, 0], G_ex[:, 1], color="white", scale=60, width=0.006, label="exact")
ax.quiver(Pg[:, 0], Pg[:, 1], res.grad[:, 0], res.grad[:, 1], color=SERIES[1], scale=60, width=0.004, label="WoS (512 walks)")
ax.legend(loc="upper left", fontsize=8, facecolor="#666666", framealpha=0.6, labelcolor="white")
ax.set_title("Gradient estimator on a Poisson problem")
savefig(fig, "B03_gradient_field"); plt.show()
rel = np.linalg.norm(res.grad - G_ex, axis=1) / np.linalg.norm(G_ex, axis=1)
print(f"relative gradient error: median {np.median(rel):.3f}, 90th percentile {np.quantile(rel, .9):.3f}  ({res.time:.2f} s)")
""")

# =====================================================================================
md(r"""
## 2. Théorie — coefficients variables (Sawhney, Seyb, Jarosz & Crane 2022)

WoS ne sait traiter que des opérateurs à coefficients **constants** : les noyaux $G$, $P$ ne sont connus en forme fermée que dans ce cas. L'idée de l'article est de transformer l'EDP
$$\nabla\cdot(\alpha\nabla u) - \sigma u = -f$$
en un Poisson écranté à coefficient **constant**, en reportant toute la variabilité dans le second membre. On procède en trois étapes (Fig. 12 de l'article).

**(i) Ordre 2 — division par α.** $\nabla\cdot(\alpha\nabla u) = \alpha\Delta u + \nabla\alpha\cdot\nabla u$, d'où
$$\Delta u + \nabla\log\alpha\cdot\nabla u - \tfrac{\sigma}{\alpha}u = -\tfrac f\alpha.$$

**(ii) Ordre 1 — Girsanov.** Le terme de dérive disparaît par le changement $U = \sqrt\alpha\,u$ (changement de mesure qui ramène le processus de diffusion à un brownien) :
$$\Delta U - \sigma'(x)U = -f'(x),\qquad f' = \frac{f}{\sqrt\alpha},\quad g' = \sqrt\alpha\,g,\quad \sigma' = \frac\sigma\alpha + \frac12\Big(\frac{\Delta\alpha}{\alpha} - \frac{|\nabla\log\alpha|^2}{2}\Big).$$
C'est ici qu'apparaît l'hypothèse $\alpha\in C^2$ : il faut $\Delta\alpha$.

**(iii) Ordre 0 — null scattering / delta tracking.** On ajoute et on retranche $\bar\sigma U$ avec $\bar\sigma>0$ constant :
$$\Delta U - \bar\sigma U = -\big(f'(x) + (\bar\sigma-\sigma'(x))\,U(x)\big).$$
Le membre de gauche est un Poisson écranté **à coefficient constant**, dont on connaît $G^{\bar\sigma}$ et $P^{\bar\sigma}$. Le membre de droite contient l'inconnue $U$ : on l'estime récursivement, comme la radiance in-scattered en rendu volumique. Aucune approximation n'a été faite, et l'égalité tient **pour tout $\bar\sigma>0$** : $\bar\sigma$ ne joue que sur la variance et le coût.

**Estimateur delta tracking (éq. 28).** Dans la boule $B(x_k,R)$, avec $\lambda=\sqrt{\bar\sigma}R$ :
* avec probabilité $P_B = \bar\sigma|G^{\bar\sigma}| = 1 - 1/I_0(\lambda)$ (**collision**), on tire $y\sim G^{\bar\sigma}/|G^{\bar\sigma}|$, on ajoute $w\,f'(y)/\bar\sigma$, on fait $w\leftarrow w\,(\bar\sigma-\sigma'(y))/\bar\sigma$ et on repart de $y$ ;
* sinon on saute uniformément sur la sphère, sans changer le poids ;
* dans la coquille ε, on renvoie $w\,g'(\bar x)$ ; à la fin, $u(x_0) = \hat U(x_0)/\sqrt{\alpha(x_0)}$.

On tire $y\sim G^{\bar\sigma}$ **exactement** : la CDF radiale est connue en forme fermée ($\int tK_0 = -tK_1$, $\int tI_0 = tI_1$, et l'identité de Wronski donne la normalisation $(1-1/I_0(\lambda))/\lambda^2$), et on l'inverse par bissection vectorisée. Choix de $\bar\sigma$ : l'article prend $\max\sigma'-\min\sigma'$ parce que $\sigma'$ change de signe. Si $\sigma'(y)<0$, le poids est multiplié par un facteur $>1$, et c'est la source des problèmes de R4.

**Next-flight (§5.2).** Variante qui fait de grands pas même quand $\bar\sigma$ est grand : dans chaque boule, une courte marche décentrée réutilise l'estimation de bord. Elle demande les noyaux $G^{\bar\sigma}$, $P^{\bar\sigma}$ **décentrés**, en séries de Bessel. **Elle n'est pas implémentée ici** : c'est une extension pour C (§6 du rapport). Le coût du delta tracking en fonction de $\bar\sigma$ (Fig. 14 de l'article) est mesuré en R4a.

**Weight windows (§5.3).** Si le poids (en espace $u$, $w\sqrt{\alpha(x_k)/\alpha(x_0)}$) sort de $[w_-,w_+]=[0.5,1.5]$, on applique une roulette russe (sous $w_-$) ou on scinde la marche en $\approx w/w_+$ copies de poids $w/m$ (au-dessus de $w_+$, règle de Booth). C'est sans biais et cela régularise les poids. Mesuré en R5.

Ci-dessous : $\alpha$ et $\sigma'$ pour le matériau stratifié, puis une marche delta tracking.
""")

code(r"""
xs = np.linspace(0, 1, 2001); P1 = np.c_[xs, np.full_like(xs, 0.5)]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
rows = []
for i, A in enumerate([0.3, 0.6, 0.9]):
    pb = layered_material(A, 2)
    axs[0].plot(xs, pb.alpha_(P1), color=SERIES[i], label=f"A = {A}")
    axs[1].plot(xs, sigma_prime(pb, P1), color=SERIES[i], label=f"A = {A}")
    lo, hi = pb.meta["sigma_prime_bounds"]
    rows.append(dict(A=A, k=2, contrast=pb.meta["contrast"], sigma_prime_min=lo, sigma_prime_max=hi,
                     sigma_bar_paper=choose_sigma_bar(lo, hi, "paper")))
axs[0].set(xlabel="x", ylabel=r"$\alpha(x)$", title=r"Diffusion coefficient $\alpha = 1 + A\sin(2\pi k x)$, k = 2")
axs[1].set(xlabel="x", ylabel=r"$\sigma'(x)$", title=r"Transformed screening $\sigma'(x)$ (symlog)", yscale="symlog")
axs[0].legend(); axs[1].legend()
fig.tight_layout(); savefig(fig, "B04_alpha_sigma_prime"); plt.show()
pd.DataFrame(rows)
""")

md(r"""
**Lecture.** $\sigma'$ prend des valeurs fortement positives dans les couches peu diffusives ($\alpha$ minimal, où $\Delta\alpha/\alpha$ est grand) et négatives dans les couches très diffusives. Quand $A\to1$, $\max\sigma'\sim\frac{(2\pi k)^2A}{2(1-A)}$ explose : à $k$ fixé, $\bar\sigma$ est multiplié par ~40 entre $A=0.3$ et $A=0.9$.
""")

code(r"""
pb = layered_material(0.6, 2)
sb = choose_sigma_bar(*pb.meta["sigma_prime_bounds"])
C, R, ev, W = trace_dt_walk(pb, (0.3, 0.5), sigma_bar=sb, eps=1e-3, rng=SEED + 3)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[1, 1.2]))
Xf, Yf, Pf, _ = grid_points(pb, 200)
plot_field(axs[0], Xf, Yf, sigma_prime(pb, Pf), diverging=True, label=r"$\sigma'$", colorbar=True)
axs[0].plot(C[:, 0], C[:, 1], "-", color=INK, lw=0.8)
isc = np.r_[False, ev == "c"]
axs[0].plot(C[isc, 0], C[isc, 1], "o", ms=3, color=SERIES[1], label="collision (y ~ G)")
axs[0].plot(C[~isc, 0], C[~isc, 1], "o", ms=3, color=SERIES[0], label="sphere jump")
axs[0].plot(*C[0], "o", ms=8, color=INK, mec="white"); axs[0].legend(fontsize=8, loc="lower right")
axs[0].set_title(f"One delta-tracking walk ({len(ev)} steps, " + r"$\bar\sigma$" + f" = {sb:.0f})")
axs[1].plot(W, color=SERIES[0]); axs[1].axhline(1, color=INK2, lw=0.8, ls="--")
axs[1].set(xlabel="step", ylabel="U-space weight w", title=r"Weight $w \leftarrow w(\bar\sigma-\sigma'(y))/\bar\sigma$ at each collision")
fig.tight_layout(); savefig(fig, "B05_delta_tracking_walk"); plt.show()
print(f"collisions: {(ev == 'c').sum()}, sphere jumps: {(ev == 'b').sum()}, final weight: {W[-1]:.3g}")
""")

md(r"""
**Lecture.** Loin du bord ($\lambda$ grand), presque tous les pas sont des collisions, avec de petits pas de taille $\sim1/\sqrt{\bar\sigma}$. Près du bord ($\lambda$ petit), les sauts sur la sphère reprennent. Le poids fait une marche multiplicative : il baisse dans les couches où $\sigma'>0$ et monte là où $\sigma'<0$. C'est ce produit aléatoire qui devient à queue lourde quand $A\to1$ (R4).

## 3. Problème de référence : matériau stratifié

$$\alpha(x,y) = 1 + A\sin(2\pi kx)\ \text{sur}\ [0,1]^2,\qquad \nabla\cdot(\alpha\nabla u) = 0,\qquad u = u_{\text{exact}}\ \text{sur le bord}.$$

Comme $\alpha$ ne dépend que de $x$, on cherche $u=u(x)$ : $(\alpha u')' = 0$, donc le flux $\alpha u'$ est constant et
$$u(x) = \frac{\int_0^x 1/\alpha}{\int_0^1 1/\alpha},\qquad \int_0^1\frac{dt}{1+A\sin 2\pi kt} = \frac{1}{\sqrt{1-A^2}}.$$
Une primitive continue de $1/(1+A\sin\theta)$ est $\frac{2}{\sqrt{1-A^2}}\arctan\frac{\tan(\theta/2)+A}{\sqrt{1-A^2}}$, plus $2\pi/\sqrt{1-A^2}$ par période. On réduit $\theta$ dans $[-\pi,\pi]$ pour éviter le saut de branche, et la solution est exacte à $10^{-13}$ près (testé contre une quadrature dans `tests/`). Le gradient vaut $u'=\sqrt{1-A^2}/\alpha$.

**Les deux paramètres de difficulté :** le contraste $(1+A)/(1-A)$ (19 pour $A=0.9$, 199 pour $A=0.99$) et la fréquence $k$. Les deux font croître $\bar\sigma\propto k^2/(1-A)$.

C'est un bon cas de référence pour tout le groupe : solution exacte, FD facile pour A (C1), et difficulté réglable. Il est publié sous forme `Problem` dans `repro/problems.py`, avec `grad_alpha`, `lap_alpha` et les bornes exactes de $\sigma'$ dans `meta`.
""")

code(r"""
pb = layered_material(0.5, 2)
X, Y, Pg, mask = grid_points(pb, 40, bbox=(0.01, 0.99, 0.01, 0.99))
res = solve_dt(pb, Pg, n_walks=256, eps=1e-4, rng=SEED)
ex = pb.exact(Pg)
fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
plot_field(axs[0], X, Y, ex, label="u"); axs[0].set_title("Layered material A=0.5, k=2 — exact")
plot_field(axs[1], X, Y, res.value, vmin=0, vmax=1, label="u"); axs[1].set_title("Delta tracking, 256 walks / point")
plot_field(axs[2], X, Y, res.value - ex, diverging=True, label="error"); axs[2].set_title("error")
fig.tight_layout(); savefig(fig, "B06a_layered_map"); plt.show()
print(f"{len(Pg)} points x 256 walks in {res.time:.1f} s; mean cost {res.steps.mean():.1f} distance queries / walk; "
      f"RMSE {np.sqrt(np.mean((res.value - ex) ** 2)):.4f} vs RMS stderr {np.sqrt(np.mean(res.stderr ** 2)):.4f}")
RESULTS["layered_map"] = dict(time=res.time, cost=res.steps.mean(), rmse=np.sqrt(np.mean((res.value - ex) ** 2)))
""")

code(r"""
xs = np.linspace(0.04, 0.96, 15); Pl = np.c_[xs, np.full_like(xs, 0.5)]
xf = np.linspace(0, 1, 600); Pf = np.c_[xf, np.full_like(xf, 0.5)]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, (A, k, ww) in zip(axs, [(0.5, 2, None), (0.8, 4, (0.5, 1.5))]):
    pb = layered_material(A, k)
    r = solve_dt(pb, Pl, n_walks=2000, rng=SEED, weight_window=ww)
    ax.plot(xf, pb.exact(Pf), color=INK2, lw=1.5, label="exact")
    ax.errorbar(xs, r.value, yerr=2 * r.stderr, fmt="o", color=SERIES[0], ms=4, capsize=2, lw=1, label="delta tracking ± 2 s.e.")
    ax.set(xlabel="x", ylabel="u(x, 0.5)", title=f"A = {A}, k = {k}" + (", weight window [0.5, 1.5]" if ww else ""))
    ax.legend(loc="upper left")
fig.tight_layout(); savefig(fig, "B06b_layered_profiles"); plt.show()
""")

md(r"""
**Lecture.** Les marches retrouvent la solution en escalier, raide dans les couches peu diffusives ($u'\propto1/\alpha$) et plate dans les couches diffusives, sans qu'aucune grille n'ait eu à résoudre ces couches.

---
## 4. R1 — Convergence en $1/\sqrt N$

**Question.** L'erreur décroît-elle en $N^{-1/2}$ pour tous les estimateurs implémentés, y compris le delta tracking avec source et absorption variables ?

**Protocole.** On prend 24 points aléatoires dans $[0.1,0.9]^2$ et $N_{\max}=2^{14}$ marches par point (ε = 10⁻⁵, pour que le biais soit négligeable). Pour chaque $N=2^j$, on découpe les $N_{\max}$ marches en $N_{\max}/N$ blocs indépendants de taille $N$ et on mesure la RMSE sur tous les blocs et tous les points. On ajuste la pente en log-log. Quatre estimateurs :
1. WoS Laplace, $u=e^x\cos y$ ;
2. WoS Poisson écranté, $\sigma=20$, avec $g\neq0$ ;
3. delta tracking sur le matériau stratifié $A=0.5,k=2$ ;
4. delta tracking sur une solution manufacturée où **α, σ et f varient tous**, en mode `paper` (source ajoutée aux collisions) et en mode `every_step` (un échantillon de source à chaque pas, notre variante).
""")

code(r"""
rng = np.random.default_rng(SEED)
pts = 0.1 + 0.8 * rng.random((24, 2))
NMAX = 2 ** 14
cases = [
    ("WoS — Laplace", TP.laplace_square(), lambda pb: solve(pb, pts, n_walks=NMAX, eps=1e-5, rng=SEED, return_samples=True)),
    ("WoS — screened Poisson σ=20", TP.poisson_square_shifted(20.0), lambda pb: solve(pb, pts, n_walks=NMAX, eps=1e-5, rng=SEED, return_samples=True)),
    ("Delta tracking — layered A=0.5,k=2", layered_material(0.5, 2), lambda pb: solve_dt(pb, pts, n_walks=NMAX, eps=1e-5, rng=SEED, return_samples=True)),
    ("Delta tracking — α,σ,f variable (paper)", manufactured_variable(0.5, 5.0), lambda pb: solve_dt(pb, pts, n_walks=NMAX, eps=1e-5, rng=SEED, return_samples=True)),
    ("Delta tracking — α,σ,f variable (every_step)", manufactured_variable(0.5, 5.0), lambda pb: solve_dt(pb, pts, n_walks=NMAX, eps=1e-5, rng=SEED, source="every_step", return_samples=True)),
]
Ns = 2 ** np.arange(2, 15)
fig, ax = plt.subplots(figsize=(7, 4.8))
rows = []
for i, (name, pb, run) in enumerate(cases):
    r = run(pb); ex = pb.exact(pts)[:, None, None]
    rmse = [np.sqrt(np.mean((r.samples.reshape(len(pts), NMAX // N, N).mean(-1)[..., None] - ex) ** 2)) for N in Ns]
    p, c = fit_loglog(Ns, rmse)
    ax.loglog(Ns, rmse, "o-", color=SERIES[i], ms=4, label=f"{name}  (slope {p:.3f})")
    rows.append(dict(estimator=name, slope=p, rmse_at_1024=rmse[list(Ns).index(1024)],
                     per_walk_std=np.sqrt(np.mean(r.samples.var(1))), time_s=r.time,
                     cost_per_walk=r.steps.mean(), time_per_walk_us=1e6 * r.time / r.samples.size))
ref_slope(ax, Ns, 0.6, -0.5, label=r"$N^{-1/2}$")
ax.set(xlabel="walks per point N", ylabel="RMSE over 24 points", title="R1 — Monte Carlo convergence")
ax.legend(fontsize=7.5, loc="lower left")
savefig(fig, "B07_R1_convergence"); plt.show()
R1 = pd.DataFrame(rows); RESULTS["R1"] = R1; R1
""")

md(r"""
**Lecture.** Toutes les pentes ajustées sont proches de $-1/2$ : chaque estimateur, delta tracking compris, est sans biais et de variance finie, et l'erreur décroît comme celle d'un Monte Carlo standard. Ce qui distingue les estimateurs, c'est la **constante** : l'écart-type par marche (colonne `per_walk_std`) et le coût par marche. Sur le problème manufacturé, la variante `every_step` réduit un peu l'écart-type par marche à nombre de pas égal. Mais dans notre implémentation, elle coûte ~3,5× plus de temps, car elle tire un $y\sim G^{\bar\sigma}$ par bissection à **chaque** pas : à temps égal, elle est **moins** efficace que l'estimateur de l'article. C'est un résultat négatif honnête, qui pourrait s'inverser avec un échantillonneur radial tabulé. Le delta tracking garde un coût en requêtes comparable à WoS tant que $\bar\sigma R^2$ reste modéré. Le temps par marche est ~10× plus élevé, à cause des fonctions de Bessel et de l'évaluation de $\sigma'$.

---
## 5. R2 — Biais et nombre de pas en fonction de ε

**Question.** La coquille ε donne-t-elle un biais négligeable et un nombre de pas en $O(\log 1/\varepsilon)$ ?

**Mesure du biais sans bruit (astuce de martingale).** Pour Laplace, $u(x_k)$ est une martingale le long de la marche : chaque saut est une moyenne exacte, donc $\mathbb E[u(x_\tau)] = u(x_0)$ exactement. Le biais vaut alors
$$\mathbb E[\hat u] - u(x_0) = \mathbb E\big[g(\bar x_\tau) - u(x_\tau)\big],$$
une quantité d'ordre ε **par marche**, dont la variance est minuscule. On peut mesurer des biais de $10^{-7}$ avec $10^5$ marches, alors qu'une comparaison directe demanderait $\sim10^{13}$ marches. On l'obtient sans nouveau code, en passant au solveur un `Problem` dont la « donnée de bord » est $g(\bar x) - u(x)$ (et `closest` = identité). Même astuce pour le delta tracking, avec $U=\sqrt\alpha u$ et les poids.

**Protocole.** ε de $10^{-1}$ à $10^{-6}$, au point $x_0=(0.3,0.5)$ : WoS sur Laplace ($10^5$ marches) et delta tracking sur le stratifié $A=0.5,k=2$ ($2\cdot10^4$ marches).
""")

code(r"""
x0 = np.array([[0.3, 0.5]])
eps_list = 10.0 ** -np.arange(1, 7)
pbL = TP.laplace_square()
bias_L = Problem(sdf=pbL.sdf, closest=lambda x: x,
                 g=lambda x: pbL.exact(geo.closest_point(pbL.sdf, x)) - pbL.exact(x))
pbS = layered_material(0.5, 2)
U = lambda x: np.sqrt(pbS.alpha_(x)) * pbS.exact(x)
bias_S = Problem(sdf=pbS.sdf, alpha=pbS.alpha, grad_alpha=pbS.grad_alpha, lap_alpha=pbS.lap_alpha, meta=pbS.meta,
                 closest=lambda x: x,
                 g=lambda x: (U(geo.closest_point(pbS.sdf, x)) - U(x)) / np.sqrt(pbS.alpha_(x)))
rows = []
for eps in eps_list:
    rL = solve(bias_L, x0, n_walks=100_000, eps=eps, rng=SEED)
    rS = solve_dt(bias_S, x0, n_walks=20_000, eps=eps, rng=SEED)
    rows.append(dict(eps=eps, bias_wos=rL.value[0], se_wos=rL.stderr[0], steps_wos=rL.steps[0],
                     bias_dt=rS.value[0], se_dt=rS.stderr[0], steps_dt=rS.steps[0]))
R2 = pd.DataFrame(rows)
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for i, (k_, lab) in enumerate([("wos", "WoS — Laplace"), ("dt", "Delta tracking — layered A=0.5,k=2")]):
    axs[0].errorbar(R2.eps, np.abs(R2[f"bias_{k_}"]), yerr=2 * R2[f"se_{k_}"], fmt="o-", color=SERIES[i], ms=4, capsize=2, label=lab)
    p, c = np.polyfit(np.log10(1 / R2.eps), R2[f"steps_{k_}"], 1)
    axs[1].plot(np.log10(1 / R2.eps), R2[f"steps_{k_}"], "o", color=SERIES[i], label=f"{lab}: {p:.2f} steps / decade")
    axs[1].plot(np.log10(1 / R2.eps), p * np.log10(1 / R2.eps) + c, "-", color=SERIES[i], lw=1)
    RESULTS[f"R2_steps_per_decade_{k_}"] = p
pb_, _ = fit_loglog(R2.eps, np.abs(R2.bias_wos)); RESULTS["R2_bias_slope_wos"] = pb_
ref_slope(axs[0], R2.eps.values, abs(R2.bias_wos[0]), 1.0, label=r"$\propto\varepsilon$")
axs[0].set(xscale="log", yscale="log", xlabel=r"$\varepsilon$", ylabel="|bias| at x0 = (0.3, 0.5)", title="R2 — bias of the ε-shell (martingale estimate)")
axs[0].invert_xaxis(); axs[0].legend(fontsize=8)
axs[1].set(xlabel=r"$\log_{10}(1/\varepsilon)$", ylabel="mean distance queries per walk", title=r"R2 — cost grows like $\log(1/\varepsilon)$")
axs[1].legend(fontsize=8)
fig.tight_layout(); savefig(fig, "B08_R2_bias_steps"); plt.show()
R2
""")

md(r"""
**Lecture.**
* **Biais** : il décroît linéairement en ε (pente ≈ 1 en log-log). C'est attendu : à l'arrêt, $|g(\bar x_\tau)-u(x_\tau)|\le\varepsilon\,\|\nabla u\|_\infty$. Dès $\varepsilon=10^{-3}$, il est très en dessous de l'erreur Monte Carlo de toute estimation raisonnable.
* **Coût** : le nombre de pas croît **linéairement en $\log(1/\varepsilon)$**, avec une pente de quelques pas par décade. Diviser ε par $10^5$ ne coûte qu'une dizaine de pas en plus. Le delta tracking hérite du même comportement, car près du bord $\lambda=\sqrt{\bar\sigma}R\to0$ et il retombe sur des sauts sur sphère ordinaires.
* C'est l'analogue de la Fig. 28 de 2022 et de la Fig. 14 de 2020. L'astuce de martingale permet de mesurer le biais jusqu'à $\varepsilon=10^{-6}$ sans le noyer dans le bruit.

---
## 6. R3 — Gain des variables de contrôle sur le gradient

**Question.** De combien les variables de contrôle de 2020 (§4.1) réduisent-elles la variance du gradient, et où ?

**Protocole.** 300 points aléatoires, 512 marches par point. On calcule **les mêmes marches** (même graine) avec et sans variables de contrôle, ce qui donne une comparaison appariée. Pour chaque point, on mesure le rapport des variances par marche (trace de la covariance du gradient), en fonction de la distance au bord. Problèmes : Laplace, Poisson avec $g\neq0$, et gradient delta tracking sur le problème manufacturé (α, σ, f variables).

*Intuition.* Sans variable de contrôle, $\tfrac2R\,\hat u(z)\,\nu$ a une variance $\sim 4u^2/R^2$, qui explose près du bord. Avec, $\tfrac2R(\hat u(z)-c)\nu$ et $\hat u(z)-c \approx \nabla u\cdot(z-x) = O(R)$ : la variance reste bornée. On s'attend donc à un gain $\sim (u/(R|\nabla u|))^2$, énorme près du bord.
""")

code(r"""
rng = np.random.default_rng(SEED + 1)
pts3 = 0.01 + 0.98 * rng.random((300, 2))
d3 = np.abs(geo.box()(pts3))
probs = [("WoS — Laplace", TP.laplace_square(), solve),
         ("WoS — Poisson, g≠0", TP.poisson_square_shifted(0.0), solve),
         ("Delta tracking — α,σ,f variable", manufactured_variable(0.5, 5.0), solve_dt)]
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2))
rows = []
for i, (name, pb, fn) in enumerate(probs):
    out = {}
    for cv in (False, True):
        r = fn(pb, pts3, n_walks=512, grad=True, control_variates=cv, rng=SEED)
        out[cv] = r
    vg0 = (out[False].grad_stderr ** 2).sum(1); vg1 = (out[True].grad_stderr ** 2).sum(1)
    gain = vg0 / vg1
    axs[0].loglog(d3, gain, "o", ms=3, alpha=0.6, color=SERIES[i], label=name)
    eg0 = np.linalg.norm(out[False].grad - pb.exact_grad(pts3), axis=1); eg1 = np.linalg.norm(out[True].grad - pb.exact_grad(pts3), axis=1)
    rows.append(dict(problem=name, median_variance_gain=np.median(gain), gain_near_boundary=np.median(gain[d3 < 0.05]),
                     gain_interior=np.median(gain[d3 > 0.25]), rmse_grad_noCV=np.sqrt(np.mean(eg0 ** 2)), rmse_grad_CV=np.sqrt(np.mean(eg1 ** 2)),
                     value_variance_gain=np.median(out[False].stderr ** 2 / out[True].stderr ** 2)))
axs[0].axhline(1, color=INK2, lw=0.8, ls="--")
axs[0].set(xlabel="distance to boundary d(x)", ylabel="variance(no CV) / variance(CV)", title="R3 — gradient variance reduction per point")
axs[0].legend(fontsize=8)
R3 = pd.DataFrame(rows); RESULTS["R3"] = R3
x = np.arange(len(R3)); wbar = 0.38
axs[1].bar(x - wbar / 2, R3.rmse_grad_noCV, wbar, color=SERIES[0], label="no control variate")
axs[1].bar(x + wbar / 2, R3.rmse_grad_CV, wbar, color=SERIES[1], label="control variates")
axs[1].set_xticks(x); axs[1].set_xticklabels([n.replace(" — ", "\n") for n in R3.problem], fontsize=8)
axs[1].set(ylabel="gradient RMSE over 300 points", title="R3 — gradient error at equal cost (512 walks)", yscale="log")
axs[1].legend(fontsize=8)
fig.tight_layout(); savefig(fig, "B09_R3_control_variates"); plt.show()
R3
""")

md(r"""
**Lecture.**
* Le gain croît quand on s'approche du bord, comme prévu : sans variable de contrôle, la variance du gradient explose en $1/d^2$ ; avec, elle reste bornée. À l'intérieur, le gain est plus modeste mais toujours > 1. C'est le cas qui compte pour la navigation de C, puisque le robot longe les murs.
* Le coût est **nul** : mêmes marches, une moyenne leave-one-out en plus.
* La variable de contrôle sur la **valeur** (2020 éq. 16) apporte un gain plus faible (colonne `value_variance_gain`), comme le dit l'article (*modest variance reduction*).
* Le gradient delta tracking (premier pas ramifié, $y\sim|\nabla G|$) profite aussi des constantes de contrôle $c$, $c_h$.

---
## 7. R4 — Delta tracking quand A → 1 et que k augmente

### 7a. Coût du delta tracking en fonction de $\bar\sigma$ (analogue de la Fig. 14)

Avant le matériau stratifié, on isole l'effet de $\bar\sigma$. On prend un problème où $\sigma'\equiv0$ : le Poisson de §1.2 ($\alpha=1$, $\sigma=0$, $u=\sin\pi x\sin\pi y+x+2y$, exact $u(0.5,0.5)=2.5$). On le résout par delta tracking en **imposant** $\bar\sigma$ de $1$ à $10^4$. Comme $\sigma'=0$, le facteur de collision $(\bar\sigma-\sigma')/\bar\sigma$ vaut exactement 1 : les poids ne bougent jamais, et seuls le coût et la variance de la source dépendent de $\bar\sigma$. Le WoS standard sert de référence.

*Remarque de protocole.* Une première version utilisait un σ constant avec $\bar\sigma=\sigma$. Elle est trompeuse : chaque collision a alors un poids nul et **absorbe** la marche, si bien que le coût *diminue* avec σ.
""")

code(r"""
rows = []
x0 = np.array([[0.5, 0.5]])
pbP = TP.poisson_square_shifted(0.0); exP = pbP.exact(x0)[0]
rW = solve(pbP, x0, n_walks=4000, rng=SEED)
for sb in 10.0 ** np.arange(0, 4.5, 0.5):
    r2 = solve_dt(pbP, x0, n_walks=2000, rng=SEED, sigma_bar=sb)
    rows.append(dict(sigma_bar=sb, u_dt=r2.value[0], se_dt=r2.stderr[0], per_walk_std=r2.stderr[0] * np.sqrt(2000),
                     cost_dt=r2.steps[0], t_dt=r2.time, efficiency=1 / (r2.stderr[0] ** 2 * r2.time)))
R4a = pd.DataFrame(rows); RESULTS["R4a"] = R4a
RESULTS["R4a_wos"] = dict(cost=rW.steps[0], per_walk_std=rW.stderr[0] * np.sqrt(4000), efficiency=1 / (rW.stderr[0] ** 2 * rW.time))
fig, axs = plt.subplots(1, 3, figsize=(15, 3.9))
axs[0].loglog(R4a.sigma_bar, R4a.cost_dt, "o-", color=SERIES[1], label="delta tracking")
axs[0].axhline(rW.steps[0], color=SERIES[0], ls="--", lw=1.5, label="standard WoS")
p, _ = fit_loglog(R4a.sigma_bar[R4a.sigma_bar >= 300], R4a.cost_dt[R4a.sigma_bar >= 300])
ref_slope(axs[0], R4a.sigma_bar.values[5:], R4a.cost_dt.values[5], 1.0, label=r"$\propto\bar\sigma$")
axs[0].set(xlabel=r"$\bar\sigma$ (imposed)", ylabel="distance queries per walk", title="R4a — cost grows with " + r"$\bar\sigma$"); axs[0].legend(fontsize=8)
axs[1].loglog(R4a.sigma_bar, R4a.per_walk_std, "o-", color=SERIES[1], label="delta tracking")
axs[1].axhline(RESULTS["R4a_wos"]["per_walk_std"], color=SERIES[0], ls="--", lw=1.5, label="standard WoS")
axs[1].set(xlabel=r"$\bar\sigma$", ylabel="std of one walk", title="small " + r"$\bar\sigma$" + ": source sampled too rarely"); axs[1].legend(fontsize=8)
axs[2].loglog(R4a.sigma_bar, R4a.efficiency, "o-", color=SERIES[1], label="delta tracking")
axs[2].axhline(RESULTS["R4a_wos"]["efficiency"], color=SERIES[0], ls="--", lw=1.5, label="standard WoS")
axs[2].set(xlabel=r"$\bar\sigma$", ylabel="1 / (variance x time)", title="efficiency"); axs[2].legend(fontsize=8)
fig.tight_layout(); savefig(fig, "B10_R4a_cost_vs_sigma_bar"); plt.show()
RESULTS["R4a_slope"] = p
print(f"exact u = {exP}; delta-tracking cost slope for sigma_bar >= 300: {p:.2f}; all estimates within "
      f"{np.max(np.abs(R4a.u_dt - exP) / R4a.se_dt):.1f} s.e. of the exact value")
R4a
""")

md(r"""
**Lecture.**
* Toutes les estimations restent sans biais, quel que soit $\bar\sigma$ : c'est la propriété clé de la transformation (iii).
* **Coût** : au-delà de $\bar\sigma R^2\sim1$, le coût croît presque **linéairement** en $\bar\sigma$. Les collisions font des pas de taille $\sim1/\sqrt{\bar\sigma}$ et la marche devient diffusive : il faut $\sim\bar\sigma\times$ (temps de sortie) pas. C'est la Fig. 14 de l'article et la motivation du **next-flight**.
* **Variance** : à petit $\bar\sigma$, la source n'est échantillonnée qu'aux (rares) collisions, avec le poids $f'/\bar\sigma$, et la variance explose. L'efficacité a donc un optimum intermédiaire, et elle reste sous celle du WoS standard qui, lui, échantillonne la source à chaque pas. Dans le matériau stratifié, $\bar\sigma$ n'est pas libre : il est imposé par l'amplitude de $\sigma'$, et on se retrouve du côté coûteux.

### 7b. Matériau stratifié : balayage en (A, k)

**Protocole.** On prend $A\in\{0.2,0.4,0.6,0.8,0.9\}$ et $k\in\{1,2,4,8\}$, au point $x_0=(0.37,0.5)$, avec $\bar\sigma = \max\sigma'-\min\sigma'$ (règle de l'article) et sans weight window. On fait 8 répétitions indépendantes de $N=500$ marches et on mesure :
* le coût par marche ;
* la RMSE **empirique** des 8 estimations par rapport à la solution exacte ;
* l'erreur-type **annoncée** (moyenne des 8 `stderr`).

Si le rapport RMSE empirique / erreur-type annoncée dépasse nettement 1, l'erreur-type **ment** : c'est la signature d'une distribution à queue lourde.
""")

code(r"""
x0 = np.array([[0.37, 0.5]])
As, ks, REPS, N = [0.2, 0.4, 0.6, 0.8, 0.9], [1, 2, 4, 8], 8, 500
rows = []
for A in As:
    for k in ks:
        pb = layered_material(A, k); ex = pb.exact(x0)[0]
        est, se, cost, tt = [], [], [], []
        for rep in range(REPS):
            r = solve_dt(pb, x0, n_walks=N, rng=SEED + 100 * rep)
            est.append(r.value[0]); se.append(r.stderr[0]); cost.append(r.steps[0]); tt.append(r.time)
        est = np.array(est)
        rows.append(dict(A=A, k=k, sigma_bar=r.info["sigma_bar"], cost=np.mean(cost), time=np.sum(tt),
                         rmse=np.sqrt(np.mean((est - ex) ** 2)), reported_se=np.mean(se),
                         ratio=np.sqrt(np.mean((est - ex) ** 2)) / max(np.mean(se), 1e-12), mean_est=est.mean(), exact=ex))
R4b = pd.DataFrame(rows); RESULTS["R4b"] = R4b
fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
for ax, col, ttl, lg in zip(axs, ["sigma_bar", "cost", "rmse", "ratio"],
                            [r"$\bar\sigma$", "distance queries / walk", "empirical RMSE (8 x 500 walks)", "RMSE / reported s.e."],
                            [True, False, True, True]):
    M = R4b.pivot(index="A", columns="k", values=col).values
    Z = np.log10(M) if lg else M
    im = ax.imshow(Z, cmap="wos_seq", origin="lower", aspect="auto")
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, f"{v:.3g}", ha="center", va="center", fontsize=7.5, color="white" if (Z[i, j] - np.nanmin(Z)) > 0.55 * (np.nanmax(Z) - np.nanmin(Z)) else INK)
    ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks); ax.set_yticks(range(len(As))); ax.set_yticklabels(As)
    ax.set(xlabel="k", ylabel="A", title=ttl + (" (log color)" if lg else "")); ax.grid(False)
fig.tight_layout(); savefig(fig, "B11_R4b_layered_sweep"); plt.show()
R4b
""")

md(r"""
**Lecture.**
* $\bar\sigma$ croît comme $k^2/(1-A)$, sur plus de trois ordres de grandeur dans la grille.
* Pour les cas faciles ($\bar\sigma\lesssim10^2$), la RMSE empirique colle à l'erreur-type annoncée (rapport ≈ 1) : l'estimateur se comporte comme en R1.
* Pour les cas durs, **l'erreur-type annoncée devient fausse** : rapport ≫ 1 (jusqu'à plusieurs centaines). L'estimation moyenne s'écarte fortement de la vraie valeur (~0.3–0.37) : elle s'effondre vers 0 quand aucune marche « lourde » n'a été tirée, ou la dépasse largement quand une seule l'a été. La variance n'est pas forcément infinie, mais elle est portée par des marches **rarissimes** à très grand poids, qu'un échantillon de 500 (ou 10⁴) marches ne contient pas. C'est le mode d'échec le plus dangereux, car **silencieux** : sans solution exacte, on ne le verrait pas.
* Le coût reste modéré parce que les poids tombent vite sous $10^{-6}$ et la roulette russe tue la marche. C'est précisément ce qui cache la queue.

### 7c. Anatomie de la queue lourde

Sur un cas dur ($A=0.9,k=4$, $2\cdot10^4$ marches), on regarde comment la moyenne se répartit entre les marches.
""")

code(r"""
pb = layered_material(0.9, 4); ex = pb.exact(x0)[0]
r = solve_dt(pb, x0, n_walks=20_000, rng=SEED, return_samples=True)
s_ = np.sort(np.abs(r.samples[0]))[::-1]
share = np.cumsum(s_) / s_.sum()
frac = np.arange(1, len(s_) + 1) / len(s_)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].hist(np.log10(np.maximum(np.abs(r.samples[0]), 1e-12)), bins=60, color=SERIES[0])
axs[0].set(xlabel=r"$\log_{10}|\hat u_i|$ (per-walk estimate)", ylabel="count", title=f"A=0.9, k=4: per-walk estimates (exact u = {ex:.3f})")
axs[1].semilogx(frac, share, color=SERIES[1])
axs[1].set(xlabel="fraction of walks (largest first)", ylabel="share of the sum", title="Lorenz curve of walk contributions")
fig.tight_layout(); savefig(fig, "B12_R4c_heavy_tail"); plt.show()
top = share[int(0.001 * len(s_))]
print(f"estimate {r.value[0]:.4f} ± {r.stderr[0]:.4f} (exact {ex:.4f}); {np.mean(np.abs(r.samples[0]) < 1e-3):.1%} of walks contribute < 1e-3; "
      f"the top 0.1% of walks carry {top:.0%} of the sum")
RESULTS["R4c"] = dict(estimate=r.value[0], stderr=r.stderr[0], exact=ex, top01_share=top)
""")

md(r"""
### 7d. Influence du choix de $\bar\sigma$

L'estimateur est sans biais pour **tout** $\bar\sigma>0$. On compare, sur un cas moyen ($A=0.6,k=2$), des multiples de la règle de l'article et la règle « majorant » ($\bar\sigma=\max\sigma'$, qui donne des poids $>1$ là où $\sigma'<0$). L'efficacité est mesurée par $1/(\text{MSE}\times\text{temps})$, avec la MSE empirique de 8 répétitions.
""")

code(r"""
pb = layered_material(0.6, 2); ex = pb.exact(x0)[0]
lo, hi = pb.meta["sigma_prime_bounds"]
choices = [("max σ' (majorant)", hi), ("0.5 × (max−min)", 0.5 * (hi - lo)), ("1 × (max−min) [paper]", hi - lo),
           ("2 × (max−min)", 2 * (hi - lo)), ("4 × (max−min)", 4 * (hi - lo))]
rows = []
for name, sb in choices:
    est, tt, cost = [], 0.0, []
    for rep in range(8):
        r = solve_dt(pb, x0, n_walks=1000, rng=SEED + rep, sigma_bar=sb)
        est.append(r.value[0]); tt += r.time; cost.append(r.steps[0])
    mse = np.mean((np.array(est) - ex) ** 2)
    rows.append(dict(rule=name, sigma_bar=sb, cost=np.mean(cost), rmse=np.sqrt(mse), time=tt, efficiency=1 / (mse * tt)))
R4d = pd.DataFrame(rows); R4d["efficiency_rel"] = R4d.efficiency / R4d.efficiency[2]; RESULTS["R4d"] = R4d
R4d
""")

md(r"""
**Lecture.** Un $\bar\sigma$ plus petit réduit le coût (moins de collisions), mais rend les facteurs $(\bar\sigma-\sigma')/\bar\sigma$ plus extrêmes : ils sont négatifs si $\bar\sigma<\max\sigma'$, et $>1$ là où $\sigma'<0$. Un $\bar\sigma$ plus grand donne des poids plus proches de 1, mais des marches plus longues. Le choix de l'article est un compromis raisonnable sans être optimal. L'article mentionne d'ailleurs qu'un $\bar\sigma$ traité comme variable de contrôle (Novák et al. 2014) serait meilleur : c'est une extension pour C.

---
## 8. R5 — Weight windows sur le cas le plus dur

**Question.** Les weight windows (§5.3) réparent-elles l'échec silencieux de R4, et à quel coût ?

**Protocole.** Cas durs $A=0.8,k=4$ ($\bar\sigma\approx1400$) et $A=0.9,k=4$ ($\bar\sigma\approx3000$), au point $x_0=(0.37,0.5)$. On compare l'absence de fenêtre aux fenêtres $[0.25,2]$, $[0.5,1.5]$ (article) et $[0.75,1.25]$, avec 12 répétitions de 1000 marches. On mesure la RMSE empirique, le temps, le coût (copies scindées comprises) et l'efficacité $1/(\text{MSE}\times\text{temps})$.
""")

code(r"""
windows = [("none", None), ("[0.25, 2]", (0.25, 2.0)), ("[0.5, 1.5] (paper)", (0.5, 1.5)), ("[0.75, 1.25]", (0.75, 1.25))]
rows = []
for A, k in [(0.8, 4), (0.9, 4)]:
    pb = layered_material(A, k); ex = pb.exact(x0)[0]
    for name, ww in windows:
        est, se, tt, cost, pop = [], [], 0.0, [], 0
        for rep in range(12):
            r = solve_dt(pb, x0, n_walks=1000, rng=SEED + 7 * rep, weight_window=ww)
            est.append(r.value[0]); se.append(r.stderr[0]); tt += r.time; cost.append(r.steps[0]); pop = max(pop, r.info["max_pop"])
        mse = np.mean((np.array(est) - ex) ** 2)
        rows.append(dict(case=f"A={A}, k={k}", window=name, mean_est=np.mean(est), exact=ex, rmse=np.sqrt(mse),
                         reported_se=np.mean(se), cost=np.mean(cost), time=tt, efficiency=1 / (mse * tt), max_population=pop))
R5 = pd.DataFrame(rows); RESULTS["R5"] = R5
fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
for i, case in enumerate(R5.case.unique()):
    sub = R5[R5.case == case]; xx = np.arange(len(sub)) + (i - 0.5) * 0.36
    axs[0].bar(xx, sub.rmse, 0.34, color=SERIES[i], label=case)
    axs[1].bar(xx, sub.cost, 0.34, color=SERIES[i], label=case)
    axs[2].bar(xx, sub.efficiency, 0.34, color=SERIES[i], label=case)
for ax, ttl in zip(axs, ["empirical RMSE (12 x 1000 walks)", "distance queries / walk (incl. splits)", "efficiency 1/(MSE x time)"]):
    ax.set_xticks(range(len(windows))); ax.set_xticklabels([w[0] for w in windows], fontsize=8)
    ax.set(title=ttl, yscale="log"); ax.legend(fontsize=8)
fig.suptitle("R5 — weight windows on the hardest layered cases", y=1.02)
fig.tight_layout(); savefig(fig, "B13_R5_weight_windows"); plt.show()
R5
""")

code(r"""
pb = layered_material(0.9, 4)
xs = np.linspace(0.04, 0.96, 13); Pl = np.c_[xs, np.full_like(xs, 0.5)]
xf = np.linspace(0, 1, 600); Pf = np.c_[xf, np.full_like(xf, 0.5)]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, (ttl, ww), c in zip(axs, [("no weight window", None), ("weight window [0.5, 1.5]", (0.5, 1.5))], SERIES[:2]):
    r = solve_dt(pb, Pl, n_walks=2000, rng=SEED, weight_window=ww)
    ax.plot(xf, pb.exact(Pf), color=INK2, lw=1.5, label="exact")
    ax.errorbar(xs, r.value, yerr=2 * r.stderr, fmt="o", color=c, ms=4, capsize=2, lw=1, label="delta tracking ± 2 s.e.")
    ax.set(xlabel="x", title=f"A = 0.9, k = 4, 2000 walks: {ttl}  ({r.time:.0f} s)"); ax.legend(loc="upper left", fontsize=8)
    RESULTS[f"R5_profile_{'ww' if ww else 'none'}"] = dict(rmse=np.sqrt(np.mean((r.value - pb.exact(Pl)) ** 2)), time=r.time)
axs[0].set_ylabel("u(x, 0.5)")
fig.tight_layout(); savefig(fig, "B14_R5_profiles"); plt.show()
""")

md(r"""
**Lecture.**
* Sans fenêtre, l'estimateur rate la solution sur les cas durs (profil écrasé vers 0, barres d'erreur trop petites). Avec la fenêtre $[0.5,1.5]$, le profil exact est retrouvé et l'erreur-type redevient honnête (RMSE empirique ≈ erreur-type annoncée).
* Le prix est un coût par marche plus élevé : la roulette ne tue plus les marches à faible poids aussi tôt, et les marches lourdes sont scindées. Mais l'efficacité $1/(\text{MSE}\times\text{temps})$ augmente fortement, parce que l'erreur passe de « fausse » à « correcte ».
* Entre fenêtres, la plus **étroite** ($[0.75,1.25]$) est la plus efficace sur nos deux cas, et ce dans deux exécutions indépendantes (6 puis 12 répétitions), avec un gain de ~2 à 5× sur la fenêtre de l'article. Elle coûte plus de requêtes, mais elle resserre davantage les poids. La fenêtre $[0.5,1.5]$ de l'article n'est donc pas optimale sur nos cas : c'est cohérent avec sa remarque selon laquelle une fenêtre **adaptative** gagnerait jusqu'à un ordre de grandeur. Avec 12 répétitions, les écarts entre fenêtres restent bruités : le tableau ci-dessus fait foi pour l'exécution courante.
* *Interprétation.* La fenêtre transforme une variable aléatoire à queue lourde (le produit des facteurs de collision) en une population de marches de poids comparables. On échange de la variance contre des marches supplémentaires, ce qui est rentable dès que la queue domine.

---
## 9. Bilan pour le rapport (section 4 « Reproduction with harder parameters »)

Le tableau ci-dessous est généré à partir des résultats du notebook. Les chiffres changent donc légèrement d'une exécution à l'autre selon la graine.
""")

code(r"""
R1, R2_, R3, R4b, R5 = RESULTS["R1"], R2, RESULTS["R3"], RESULTS["R4b"], RESULTS["R5"]
hard = R4b.sort_values("sigma_bar").iloc[-1]
ww = R5[(R5.case == "A=0.9, k=4")].set_index("window")
summary = pd.DataFrame([
    ("R1", "fitted convergence slopes (5 estimators)", f"{R1.slope.min():.3f} … {R1.slope.max():.3f} (theory −0.5)"),
    ("R2", "bias of the ε-shell", f"∝ ε^{RESULTS['R2_bias_slope_wos']:.2f}; {abs(R2_.bias_wos.iloc[3]):.1e} at ε = 1e-4"),
    ("R2", "cost per decade of ε (WoS / delta tracking)", f"{RESULTS['R2_steps_per_decade_wos']:.2f} / {RESULTS['R2_steps_per_decade_dt']:.2f} steps"),
    ("R3", "median gradient variance gain with control variates", ", ".join(f"{g:.1f}x" for g in R3.median_variance_gain)),
    ("R3", "… near the boundary (d < 0.05)", ", ".join(f"{g:.0f}x" for g in R3.gain_near_boundary)),
    ("R4a", "delta-tracking cost, σ̄ = 1 → 1e4 (σ' ≡ 0)", f"{RESULTS['R4a'].cost_dt.iloc[0]:.0f} → {RESULTS['R4a'].cost_dt.iloc[-1]:.0f} queries / walk (slope {RESULTS['R4a_slope']:.2f}; WoS: {RESULTS['R4a_wos']['cost']:.0f})"),
    ("R4b", f"hardest case A={hard.A}, k={int(hard.k)} (σ̄ = {hard.sigma_bar:.0f})", f"mean estimate {hard.mean_est:.3f} vs exact {hard.exact:.3f}; RMSE / reported s.e. = {hard.ratio:.1f}"),
    ("R4c", "share of the sum carried by top 0.1% walks (A=0.9, k=4)", f"{RESULTS['R4c']['top01_share']:.0%}"),
    ("R5", "A=0.9,k=4 RMSE: no window → [0.5,1.5]", f"{ww.loc['none', 'rmse']:.3f} → {ww.loc['[0.5, 1.5] (paper)', 'rmse']:.3f}"),
    ("R5", "efficiency gain of [0.5,1.5]", f"{ww.loc['[0.5, 1.5] (paper)', 'efficiency'] / ww.loc['none', 'efficiency']:.0f}x"),
], columns=["exp.", "quantity", "value"])
print(f"total notebook run time: {(time.perf_counter() - T_START) / 60:.1f} min")
summary
""")

md(r"""
### Messages pour le rapport

1. **Les estimateurs reproduits sont sans biais et convergent en $N^{-1/2}$** (R1), y compris le delta tracking avec α, σ et f variables. Le seul biais est celui de la coquille ε, qui est linéaire en ε et mesurable sans bruit par l'astuce de martingale. Le coût, lui, est logarithmique en $1/\varepsilon$ (R2) : les affirmations des deux articles tiennent.
2. **Les variables de contrôle sont gratuites et décisives pour le gradient près du bord** (R3), où la variance passe de $O(1/d^2)$ à $O(1)$.
3. **Paramètres plus durs que l'article :** quand le contraste $(1+A)/(1-A)$ ou la fréquence $k$ augmentent, $\bar\sigma\propto k^2/(1-A)$ explose. Le delta tracking « nu » échoue alors **silencieusement** : la distribution des poids devient à queue lourde, et l'erreur-type annoncée sous-estime l'erreur réelle de plusieurs ordres de grandeur (R4). C'est un résultat que l'article ne montre pas.
4. **Les weight windows corrigent cet échec** sur nos cas durs, avec un gain d'efficacité important (R5). Elles ne règlent pas le coût du delta tracking, quasi linéaire en $\bar\sigma$ (R4a), qui motive le next-flight.

### Passage de relais

* **A** : `layered_material(A, k)` est un `Problem` complet (`alpha`, `grad_alpha`, `lap_alpha`, `exact`, `exact_grad`) pour C1 et C3. `wos.geometry.comb` fournit le domaine à détails fins pour C2. L'astuce de martingale (§5) permet de mesurer le biais de la marche discrétisée d'Euler–Maruyama avec peu de variance pour C3 : il suffit de remplacer la donnée de bord par $g(\bar x)-u(x)$.
* **C** : `solve(pb, x, grad=True)` donne $\nabla u$ pour Laplace ; `solve_dt(pb, x, grad=True, weight_window=(0.5, 1.5))` donne $\nabla u$ avec un terrain α(x), à condition que $\alpha\in C^2$ et que `grad_alpha` et `lap_alpha` soient fournis. Ne pas oublier `control_variates=True` (par défaut) près des murs. `wos.geometry.corridor` est prêt pour N3. Pour N4 (bord net lissé), R4 prédit l'échec : $\Delta\alpha\sim1/\delta^2$, donc $\bar\sigma\sim1/\delta^2$.
* **Limites connues de ce code** : 2D seulement, pas de dérive $\vec\omega$, pas de next-flight, bornes de $\sigma'$ estimées sur une grille si elles ne sont pas fournies dans `meta` (un pic manqué ne biaise pas, mais augmente la variance).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                "language_info": {"name": "python"}})
nbf.write(nb, ROOT / "B_reproduction_TP.ipynb")
print("written", len(cells), "cells")
