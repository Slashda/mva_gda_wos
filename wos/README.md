# `wos/` — code WoS commun

`core.py` est le module **commun** (écrit par C, utilisé par `navigation/` et `baselines/`). La piste B **ne le modifie pas** : elle réutilise ses fonctions et ajoute ce qui lui manque dans des fichiers à côté.

## Qui fait quoi

| Fichier | Contenu | Remarque |
|---|---|---|
| `core.py` (commun) | `Problem`, `sdf_disk/box/segment`, `csg_*`, `closest_boundary_point`, `solve_wos`, `estimate_gradient` | référence partagée |
| `core_ext.py` (B) | `Problem` = sous-classe de `core.Problem` (+ `exact_grad`, `bbox`, `name`, `closest`, `meta`) ; `solve()` ; `WoSResult`, `grid_points`, `trace_walk` | `solve` ajoute ce qui manque à `solve_wos` pour les expériences de B : Poisson **écranté** (σ constant), **nombre de pas** par marche, erreurs-types, échantillons par marche, gradient avec variables de contrôle |
| `geometry.py` (B) | SDF sous forme de **fonctions** : `disk`, `box`, `segment`, `capsule`, `union`, `intersection`, `difference`, `closest_point` = enveloppes de `core.sdf_*` / `core.csg_*` / `core.closest_boundary_point` ; en plus `annulus`, `polygon`, `comb`, `corridor`, `translate`, `sdf_grad` | |
| `kernels.py` (B) | fonctions de Green et noyaux de Poisson harmoniques et de Yukawa, échantillonneurs **exacts** (`y ~ G`, `y ~ \|∇G\|`, `y ~ G^σ`) | |
| `problems.py` (B) | problèmes à solution exacte : `laplace_square`, `laplace_disk`, `poisson_square(sigma)`, `poisson_square_shifted(sigma)`, et **`stratified(A, k)`** pour `baselines/problems.get_stratified` | |
| `plotting.py` (B) | style, palette, `plot_field`, `draw_walk`, `fit_loglog`, `savefig` (vers `figures/<piste>/`) | |

`wos/` n'a pas de `__init__.py` : on importe les modules directement (`from wos.core_ext import solve`, `from wos import geometry as geo`).

## Conventions (celles de `core.py`)

* **EDP** : `-div(alpha grad u) + sigma u = f` dans Ω, `u = g` sur ∂Ω (= éq. 1 de l'article 2022 sans dérive).
* **Points** : tableaux `(N, 2)`. **SDF** : négative à l'intérieur.
* **Champs** : `None`, un scalaire (enveloppé en `core_ext.Const`, donc appelable) ou une fonction vectorisée `(N,2) -> (N,)`. Un `core_ext.Problem` se passe donc tel quel à `core.solve_wos` / `core.estimate_gradient`.

```python
from wos import core, geometry as geo
from wos.core_ext import Problem, solve
pb = Problem(sdf=geo.box(), g=lambda x: x[:, 0], exact=lambda x: x[:, 0])
core.solve_wos(pb, [[0.3, 0.5]], n_walks=4096)          # solveur commun
solve(pb, [[0.3, 0.5]], n_walks=4096).value             # même quantité, + stderr, steps, ...
```

Les coefficients **variables** (delta tracking, weight windows) sont dans `repro/delta_tracking.py` (`solve_dt`), avec le même `Problem`. Les scènes détaillées des figures des articles (capsules accélérées par Numba, rendu WoS RGB 2D/3D) sont dans `repro/scenes.py` et `repro/paper_scenes.py`.

## Tests

```bash
python -m pytest -q tests/
```

`tests/test_interop.py` vérifie que `core.solve_wos` et `core_ext.solve` donnent la même valeur sur des problèmes à solution exacte, et que les SDF de `geometry.py` coïncident avec celles de `core.py`.
