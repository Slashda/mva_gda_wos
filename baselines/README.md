# Piste A : baselines (FD, Euler-Maruyama)

- `problems.py` : problèmes jouets (plaque, disques, peigne) au format `Problem`.
- `fd.py` : différences finies, α et σ variables.
- `em_walk.py` : marche d'Euler-Maruyama (Feynman-Kac), dérive ∇α.
- `utils.py` : chronomètre, erreurs, sauvegarde, `closest_point`, choix du solveur WoS.
- `wos_ref.py` : WoS **provisoire** (α = 1), utilisé tant que `wos/core.py` n'existe pas.

Tests : `pytest baselines/ -s`. Expériences : `python baselines/exp_sanity.py` (idem `exp_c1` … `exp_c4`),
option `--plot-only` pour refaire la figure depuis `baselines/results/`.
Les figures (PDF, format une colonne) sont écrites dans `figures/A/` ; `python baselines/fig_setups.py` produit la figure des problèmes test `figures/A/setups.pdf`.

À brancher sur le code commun (chercher `ADAPTER`) : `Problem` et `solve_wos` de `wos/core.py`,
`stratified` et le WoS à α variable de B, les couloirs et l'intégrateur de C.
