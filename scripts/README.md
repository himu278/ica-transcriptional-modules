# scripts/ — command-line entry points

Run from the repository root with the virtual environment activated. The scripts contain little
analysis code themselves; they call the package in `src/icadrug/`.

| Script | What it does | Typical command |
|---|---|---|
| `download_data.py` | Downloads the 3 public input files (GDSC2 + DepMap) into `data/raw/`; skips files already there | `python scripts/download_data.py` |
| `run_all.py` | Runs the whole real-data analysis end to end and writes tables and figures to `results/` | `python scripts/run_all.py --n-jobs 4` |
| `run_simulation.py` | Simulation study: when ICA-based selection beats PCA-based regression, and why genes should not be scaled before ICA. Output in `results/simulation/` | `python scripts/run_simulation.py` |

## Options of `run_all.py`
| Option | Meaning |
|---|---|
| *(none)* | Full analysis: the 18 drugs in `src/icadrug/config.py`, 5-fold CV and leave-one-lineage-out |
| `--quick` | 5 drugs, lighter settings; a few minutes, to check that everything works |
| `--synthetic` | Simulated data, no download; output to `results/synthetic/` (git-ignored) |
| `--n-jobs 4` | Analyse 4 drugs in parallel |
| `--response AUC` | Use AUC instead of ln IC50 as the response |
| `--out DIR` | Write outputs to another folder |
