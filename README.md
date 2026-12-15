# Independent Transcriptional Modules for Cancer Drug-Response Regression

[![tests](https://github.com/himu278/ica-transcriptional-modules/actions/workflows/tests.yml/badge.svg)](https://github.com/himu278/ica-transcriptional-modules/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.13-blue) ![license](https://img.shields.io/badge/license-MIT-green)

**Problem.** Predict how sensitive a cancer cell line is to a drug (GDSC2 ln IC50) from its gene
expression (DepMap RNA-seq, about 19,000 genes), using **independent component analysis (ICA)** inside
the regression, and test honestly whether ICA adds anything beyond standard methods.

**Method.** Stabilized (Icasso-style) ICA extracts independent *transcriptional modules*; each cell
line's module activities are the regressors. The ICA-based models are compared with elastic net and
ridge on all genes, principal component regression (PCR), PLS, supervised principal components and
lasso on principal component scores, under **5-fold cross-validation and leave-one-lineage-out
validation** (predicting a cancer type never seen in training), with split-conformal 90% prediction
intervals.

**Key results** (18 GDSC2 drugs, 548–705 cell lines each).
- Gene-level elastic net and ridge predict best (median Spearman ρ ≈ 0.61). ICA-based regressions reach
  ≈ 0.53 and behave like PCR on the same 30 components: regression on all 30 ICs gives exactly the same
  predictions as PCR(30) (largest difference 5e-14), because ICA only rotates the principal subspace.
- The 30 stabilized modules are biologically clear (melanocyte SOX10/TYR, T cell CD3D/LCK,
  neuroblastoma MYCN/PHOX2B, interferon, EMT, squamous, epithelial) and reproducible.
- So ICA gives **interpretable modules at the accuracy of PCR**; a simulation shows it can also improve
  accuracy when the response depends on a few strongly non-Gaussian modules and samples are few.
- Scaling genes to unit variance before ICA destroys module recovery; use centred, unscaled expression.
- Conformal 90% intervals hold under random CV (coverage 0.91) but can fail badly for some unseen cancer types.

![Per-drug Spearman correlation by model](results/figures/fig1_rho_by_model.png)

## Skills shown
Python package design (scikit-learn-style estimators), reproducible pipelines, cross-validation that
avoids leakage (lineage hold-out, unlabeled-data ICA without test lines), statistical comparison of
models, conformal prediction, simulation studies, unit tests with GitHub Actions, high-performance
computing (the full study ran as SLURM job arrays on Georgia State University's ARCTIC cluster).

## Quick start
```bash
git clone https://github.com/himu278/ica-transcriptional-modules.git
cd ica-transcriptional-modules
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/run_all.py --synthetic                    # demo on simulated data, no download
python scripts/download_data.py                          # public GDSC2 + DepMap 24Q2 data (~0.5 GB)
python scripts/run_all.py --n-jobs 4                     # full 18-drug analysis -> results/
python scripts/run_simulation.py                         # when does ICA help? -> results/simulation/
pytest -q                                                # checks, incl. ICR(all k) = PCR(k)
```

## Repository guide
| Folder | What it contains |
|---|---|
| `src/icadrug/` | The Python package: data loading, stabilized ICA, models, evaluation, plots, simulation |
| `scripts/` | Command-line entry points (download data, run the analysis, run the simulation) |
| `tests/` | Automatic checks run by GitHub Actions on every push |
| `notebooks/` | Walk-through notebooks that read the data and results |
| `data/` | Where the downloaded public data go (not stored in git); sources and licences |
| `results/` | Outputs; selected figures are included |

This repository contains the code and main results of an ongoing research project; further theory and
analyses are in preparation for publication.

## Data
GDSC2 (Genomics of Drug Sensitivity in Cancer) and DepMap 24Q2 expression, both public; see
`data/README.md` for links and licences. Raw data are not stored in this repository.

## Author
Umma Hafsah Himu, PhD student, Department of Mathematics and Statistics, Georgia State University
(uhimu1@student.gsu.edu). MIT License.

Developed with AI coding assistance (Claude); all analyses were designed, run and checked by the author.
