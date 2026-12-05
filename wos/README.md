# `wos/` — helpers communs (proposition de la piste B)

On n'a pas pu faire la séance commune du 04/12. Ce dossier propose donc une base pour `wos/core.py`, à adapter ensemble lors de la mise en commun. Tout est en Python + NumPy, en 2D, avec des marches vectorisées par lots.

## Conventions

* **EDP** (article 2022, éq. 1, sans dérive) : `div(alpha grad u) - sigma u = -f` dans Ω, et `u = g` sur ∂Ω.
  Attention au signe : l'article 2020 écrit `Δu = f`.
* **Points** : tableaux `(N, 2)`. Les **champs** sont `None`, un scalaire, ou une fonction vectorisée `(N,2) -> (N,)`.
  `grad_alpha` et `exact_grad` renvoient `(N,2)`.
* **SDF** : négative à l'intérieur ; `|sdf|` donne le rayon de la plus grande boule vide.

## Interface `Problem` (celle du plan, plus des champs optionnels)

```python
from wos import Problem, geometry as geo
pb = Problem(sdf=geo.box(), alpha=None, grad_alpha=None, lap_alpha=None,
             sigma=None, f=None, g=lambda x: x[:, 0], exact=lambda x: x[:, 0],
             # optionnels :
             exact_grad=None, bbox=(0, 1, 0, 1), name="", closest=None, meta={})
```

* `closest` : projection exacte sur le bord, si on la connaît. Par défaut, on projette le long de ∇sdf.
* `meta["sigma_prime_bounds"]` : bornes exactes de σ' (sinon estimées sur une grille par `repro.delta_tracking`).

## Ce qu'il y a dedans

| Module | Contenu |
|---|---|
| `geometry.py` | `disk`, `box`, `annulus`, `segment`, `capsule`, `polygon` (exact), `union`/`intersection`/`difference`/`translate`, `comb` (peigne, pour C2), `corridor` (pour N3), `closest_point`, `sdf_grad` |
| `kernels.py` | Fonctions de Green et noyaux de Poisson harmoniques et de Yukawa sur le disque, et leurs gradients. Échantillonneurs **exacts** : `y ~ G` (r = R√(U₁U₂)), `y ~ \|∇G\|` (inverse en forme fermée), `y ~ G^σ` (CDF fermée + bissection) |
| `core.py` | `solve(pb, x, n_walks, eps, grad, control_variates)` : WoS pour Laplace, Poisson et Poisson écranté (coefficients constants). Avec `grad=True`, gradient avec variables de contrôle (leave-one-out). `trace_walk` pour les figures |
| `problems.py` | Problèmes à solution exacte : `laplace_square`, `laplace_disk`, `poisson_square(sigma)`, `poisson_square_shifted(sigma)` |
| `plotting.py` | `use_style`, palette, `plot_field`, `draw_walk`, `fit_loglog`, `ref_slope`, `savefig` (vers `figures/<piste>/`) |

Les coefficients **variables** (delta tracking et weight windows) sont dans `repro/delta_tracking.py` (`solve_dt`), avec la même interface et le même `WoSResult`.

Pour les **scènes détaillées** (des centaines ou milliers de primitives, courbes bilatérales, RGB, 3D), voir `repro/scenes.py` : des capsules exactes accélérées par Numba et un k-d tree, et `render(scene, pts, spp)`, un WoS vectoriel 2D/3D. `repro/paper_scenes.py` reconstruit les scènes des figures des articles (notebook `B_cas_concrets_TP.ipynb`).

## Résultat (`WoSResult`)

`value`, `stderr` (P,) · `grad`, `grad_stderr` (P,2) · `steps` = requêtes de distance moyennes par marche (le coût) ·
`samples` (P,N) si `return_samples=True` · `time` · `info`.

## Pour A et C

* **A (références)** : branchez vos solveurs FD et Euler–Maruyama sur n'importe quel `Problem`. Utilisez `pb.alpha_(x)`, `pb.f_(x)`, `pb.g_(x)` (qui gèrent les valeurs par défaut) et `grid_points(pb, n)` pour la grille et le masque. Pour mesurer le biais sans bruit, utilisez l'astuce de martingale du notebook B (§5).
* **C (navigation)** : `solve(pb, x, grad=True)` donne ∇u à coût quasi nul en plus de u. Pour un terrain α(x), utilisez `solve_dt(..., grad=True, weight_window=(0.5, 1.5))`, en fournissant `grad_alpha` et `lap_alpha` (il faut α ∈ C²).

## Tests

```bash
python -m pytest -q tests/
```
