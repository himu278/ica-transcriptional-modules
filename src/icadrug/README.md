# src/icadrug/ — the analysis package

| Module | What it does |
|---|---|
| `config.py` | All settings in one place: drugs, number of genes, number of components, CV folds, seeds |
| `data.py` | Loads and joins GDSC2 responses with DepMap expression; synthetic data for tests and demos |
| `ica.py` | `StabilizedICA`: many FastICA runs, clustering of components (Icasso-style), stability index |
| `models.py` | Model families: genes (elastic net, ridge), PCA, PLS, ICA (all modules, lasso, stability × relevance), tissue-only |
| `evaluation.py` | Random and leave-one-lineage-out CV without leakage, metrics, conformal intervals, model comparison |
| `interpret.py` | Top genes per module, lineage association, modules selected per drug |
| `plots.py` | Figures written to `results/figures/` |
| `simulation.py` | Simulation study with planted non-Gaussian modules |
