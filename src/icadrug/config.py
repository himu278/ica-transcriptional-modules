"""Central configuration. Every analysis choice is fixed here BEFORE results are seen."""
from dataclasses import dataclass, field
from pathlib import Path

# Drugs chosen a priori to span mechanisms (targeted kinase inhibitors, DNA-damage
# agents, antimetabolites, anti-apoptotic, CDK4/6, PARP). Names must match GDSC2
# DRUG_NAME (case-insensitive). Unmatched names are logged and skipped.
DEFAULT_DRUGS = [
    "Trametinib", "Selumetinib", "Dabrafenib",          # MAPK pathway
    "Lapatinib", "Erlotinib", "Afatinib",               # EGFR/ERBB
    "Dasatinib", "Nilotinib",                           # ABL / SRC
    "Nutlin-3a (-)",                                    # MDM2 / p53
    "Camptothecin", "Topotecan", "Cisplatin",           # DNA damage
    "Docetaxel", "Gemcitabine", "5-Fluorouracil",       # cytotoxic
    "Olaparib", "Venetoclax", "Palbociclib",            # PARP / BCL2 / CDK4-6
]


@dataclass
class Config:
    data_dir: Path = Path("data/raw")
    out_dir: Path = Path("results")
    fig_dir: Path = Path("figures")
    response: str = "LN_IC50"          # or "AUC"
    drugs: list = field(default_factory=lambda: list(DEFAULT_DRUGS))
    min_lines: int = 400               # drop drugs with fewer matched cell lines
    n_genes: int = 5000                # top-variance genes, chosen INSIDE training folds
    k_ica: int = 30                    # number of components for PCR(k)/ICR(k)
    k_grid: tuple = (5, 10, 20, 30, 50)
    pls_grid: tuple = (2, 5, 10, 20)
    spc_m_grid: tuple = (50, 100, 250, 500, 1000)
    spc_c_grid: tuple = (1, 2, 3)
    stabrel_m_grid: tuple = (2, 5, 10, 15, 20, 30)
    ica_runs: int = 20                 # FastICA restarts for stabilized ICA
    outer_folds: int = 5
    repeats: int = 1
    inner_folds: int = 5
    lolo_min_size: int = 20            # lineages with >= this many lines are held out
    lolo_max_lineages: int = 0         # 0 = all eligible lineages
    conformal_alpha: float = 0.10
    conformal_models: tuple = ("enet", "icr_lasso")
    noninf_margin: float = 0.02        # non-inferiority margin on Spearman rho
    seed: int = 2026
    n_jobs: int = 1
    model_set: str = "all"           # "all"; "latent" = elastic net/ridge + PCA + ICA only (sensitivity runs);
                                     # "nonlinear" = elastic net/ridge + random forest / boosting on genes, PCs, ICs
    schemes: tuple = ("random", "lolo")   # outer CV schemes to run
    ica_seed_offset: int = 0              # added to the FastICA seed (seed-sensitivity runs)

    @classmethod
    def quick(cls, **kw):
        """Fast settings for a smoke run (minutes, not hours)."""
        base = dict(drugs=["Trametinib", "Dabrafenib", "Nutlin-3a (-)", "Camptothecin", "Docetaxel"],
                    n_genes=2000, ica_runs=8, outer_folds=3, inner_folds=3, lolo_max_lineages=6,
                    spc_m_grid=(50, 250, 1000), spc_c_grid=(1, 2), k_grid=(5, 10, 20, 30))
        base.update(kw)
        return cls(**base)
