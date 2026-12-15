"""Simulation study: when can ICA-based component selection beat PCA-based regression?

Data model (genes as the ICA "samples", like the real analysis):
    X = A S^T / sqrt(k) + noise,   A: n x k source activities (EQUAL variance),
                                   S: p x k gene weights (metagenes)
    y = A[:, 0] + sigma * e        (response driven by ONE source)
Gene weights S = sqrt(g) * Laplace/sqrt(2) + sqrt(1-g) * N(0,1), so g in [0,1] controls
non-Gaussianity (g = 0: Gaussian, ICA cannot identify the sources; g = 1: Laplace).

Because all k sources have equal variance, the principal components are arbitrary rotations
inside the source subspace: the relevant source is spread over many PCs, so PCR or lasso on PC
scores must spend many parameters, while ICA (if g > 0) can isolate it in ONE component.
The benefit is expected to grow as n shrinks and to vanish as g -> 0.
"""
import numpy as np
import pandas as pd

from .config import Config
from .data import Dataset
from .evaluation import metrics, random_splits
from .models import GeneFamily, ICAFamily, PCAFamily, PLSFamily


def simulate(n=200, p=1000, k=20, g=1.0, noise=1.0, r2=0.5, seed=0):
    rng = np.random.default_rng(seed)
    S = np.sqrt(g) * rng.laplace(size=(p, k)) / np.sqrt(2) + np.sqrt(1 - g) * rng.normal(size=(p, k))
    A = rng.normal(size=(n, k))
    X = A @ S.T / np.sqrt(k) * 3.0 + noise * rng.normal(size=(n, p))
    sigma = np.sqrt((1 - r2) / r2)
    y = A[:, 0] + sigma * rng.normal(size=n)
    return X, y, A


def sim_config(k):
    return Config(n_genes=10**9, k_ica=k, ica_runs=10, k_grid=(2, 5, 10, k), stabrel_m_grid=(1, 2, 3, 5, 10, k),
                  pls_grid=(1, 2, 3, 5, 10), inner_folds=5, outer_folds=5)


def run_simulation(n_grid=(150, 400), g_grid=(0.0, 0.5, 1.0), reps=10, p=1000, k=20, seed=2026):
    rows = []
    meta = None
    for n in n_grid:
        for g in g_grid:
            for r in range(reps):
                X, y, _ = simulate(n=n, p=p, k=k, g=g, seed=seed + 1000 * r + int(100 * g) + n)
                meta = pd.DataFrame({"lineage": ["L"] * n})
                cfg = sim_config(k)
                fams = [GeneFamily(cfg), PCAFamily(cfg), PLSFamily(cfg), ICAFamily(cfg)]
                pred = {}
                for sp in random_splits(n, 5, 1, seed + r):
                    tr, te = sp["train"], sp["test"]
                    ctx = dict(seed=seed + r, exclude_ids=set())
                    for fam in fams:
                        for name, yh in fam.fit_predict(X[tr], y[tr], meta.iloc[tr], X[te], meta.iloc[te], ctx).items():
                            pred.setdefault(name, np.empty(n))[te] = yh
                for name, yh in pred.items():
                    m = metrics(y, yh)
                    r2_oos = 1 - np.mean((y - yh) ** 2) / np.var(y)
                    rows.append(dict(n=n, g=g, rep=r, model=name, spearman=m["spearman"], r2=r2_oos))
    return pd.DataFrame(rows)


def summarize(df):
    return df.groupby(["n", "g", "model"])[["spearman", "r2"]].agg(["mean", "std"]).round(3)


def scaling_check(g_grid=(0.0, 0.5, 1.0), n=400, p=1000, k=20, reps=3, seed=7):
    """Source recovery of stabilized ICA with vs without unit-variance gene scaling.
    Recovery = mean over true sources of max |corr(IC cell-line score, true activity)|."""
    from .ica import StabilizedICA
    from .models import GenePrep
    rows = []
    for g in g_grid:
        for r in range(reps):
            X, _, A = simulate(n=n, p=p, k=k, g=g, seed=seed + r)
            for scale in (True, False):
                Z = GenePrep(p, scale=scale).fit(X).transform(X)
                F = StabilizedICA(k, n_runs=10, random_state=r).fit(Z).transform(Z)
                C = np.abs(np.corrcoef(F.T, A.T)[:k, k:])
                rows.append(dict(g=g, rep=r, gene_scaling=scale, recovery=C.max(axis=0).mean()))
    return pd.DataFrame(rows).groupby(["g", "gene_scaling"])["recovery"].agg(["mean", "std"]).round(3)


# ---------------------------------------------------------------------------- theory check
def theory_r2(m, n_train, r2=0.5):
    """Expected out-of-sample R^2 of OLS with m regressors + intercept containing all relevant
    signal, Gaussian random design (Breiman & Freedman 1983): MSE = s2 (1 + q/(n - q - 1)),
    q = m + 1. Var(y) = 1/r2 * signal variance (signal variance = 1)."""
    q = m + 1
    s2 = (1 - r2) / r2
    if n_train - q - 1 <= 0:
        return np.nan
    return 1 - s2 * (1 + q / (n_train - q - 1)) / (1 + s2)


def simulate_m(n=200, p=1000, k=20, m=1, g=1.0, noise=1.0, r2=0.5, seed=0):
    """As simulate(), but the response depends on the first m sources: y = sum_j a_j / sqrt(m) + e."""
    rng = np.random.default_rng(seed)
    S = np.sqrt(g) * rng.laplace(size=(p, k)) / np.sqrt(2) + np.sqrt(1 - g) * rng.normal(size=(p, k))
    A = rng.normal(size=(n, k))
    X = A @ S.T / np.sqrt(k) * 3.0 + noise * rng.normal(size=(n, p))
    y = A[:, :m].sum(axis=1) / np.sqrt(m) + np.sqrt((1 - r2) / r2) * rng.normal(size=n)
    return X, y


def run_theory_check(n_grid=(100, 150, 250, 400), m_grid=(1, 3, 5, 10, 20), reps=10, p=1000, k=20,
                     seed=2026):
    from .models import ICAFamily, PCAFamily
    rows = []
    for n in n_grid:
        for m in m_grid:
            for r in range(reps):
                X, y = simulate_m(n=n, p=p, k=k, m=m, seed=seed + 7919 * r + 31 * m + n)
                meta = pd.DataFrame({"lineage": ["L"] * n})
                cfg = sim_config(k)
                cfg.stabrel_m_grid = tuple(sorted({1, 2, 3, 5, 10, 15, k}))
                pred = {}
                for sp in random_splits(n, 5, 1, seed + r):
                    tr, te = sp["train"], sp["test"]
                    ctx = dict(seed=seed + r, exclude_ids=set())
                    for fam in (PCAFamily(cfg), ICAFamily(cfg)):
                        for name, yh in fam.fit_predict(X[tr], y[tr], meta.iloc[tr], X[te], meta.iloc[te], ctx).items():
                            if name in ("pcr_k", "icr_lasso", "icr_stabrel", "pc_lasso"):
                                pred.setdefault(name, np.empty(n))[te] = yh
                for name, yh in pred.items():
                    rows.append(dict(n=n, m=m, rep=r, model=name,
                                     r2=1 - np.mean((y - yh) ** 2) / np.var(y)))
    df = pd.DataFrame(rows)
    nt = {n: int(round(0.8 * n)) for n in n_grid}
    df["theory_pcr_k"] = [theory_r2(k, nt[n]) for n in df.n]
    df["theory_oracle_icr"] = [theory_r2(m, nt[n]) for n, m in zip(df.n, df.m)]
    return df
