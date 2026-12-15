"""Interpretation: stabilized ICA on all matched lines, top genes per module, module-lineage
association, and which modules each drug's ICR-lasso selects (full-data fit, descriptive only)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from .ica import StabilizedICA
from .models import GenePrep


def fit_modules(ds, cfg):
    ids = ds.resp.dropna(how="all").index
    X = ds.expr.loc[ids]
    prep = GenePrep(cfg.n_genes, scale=False).fit(X.to_numpy(dtype=float))
    genes = X.columns.to_numpy()[prep.idx_]
    ica = StabilizedICA(cfg.k_ica, n_runs=cfg.ica_runs, random_state=cfg.seed).fit(prep.transform(X.to_numpy(dtype=float)))
    scores = pd.DataFrame(ica.transform(prep.transform(X.to_numpy(dtype=float))), index=ids,
                          columns=[f"IC{i + 1}" for i in range(ica.components_.shape[1])])
    return ica, genes, scores


def top_genes(ica, genes, n=25):
    rows = []
    for j in range(ica.components_.shape[1]):
        w = ica.components_[:, j]
        for r, g in enumerate(np.argsort(w)[::-1][:n]):
            rows.append(dict(ic=f"IC{j + 1}", rank=r + 1, gene=genes[g], weight=float(w[g]),
                             stability=float(ica.stability_[j])))
    return pd.DataFrame(rows)


def lineage_association(scores, meta):
    """eta^2 (between-lineage variance share) per IC; high = lineage/tissue module."""
    lin = meta.loc[scores.index, "lineage"]
    out = []
    for c in scores.columns:
        s = scores[c]
        grand = s.mean()
        between = sum(len(g) * (g.mean() - grand) ** 2 for _, g in s.groupby(lin))
        total = ((s - grand) ** 2).sum()
        top = s.groupby(lin).mean().sort_values(ascending=False)
        out.append(dict(ic=c, eta2=float(between / total), top_lineage=top.index[0]))
    return pd.DataFrame(out)


def drug_module_selection(ds, cfg, scores):
    rows = []
    for d in ds.resp.columns:
        y = ds.resp[d].dropna()
        F = StandardScaler().fit_transform(scores.loc[y.index])
        las = LassoCV(alphas=50, cv=KFold(cfg.inner_folds, shuffle=True, random_state=cfg.seed),
                      max_iter=10000).fit(F, y.to_numpy())
        for c, b in zip(scores.columns, las.coef_):
            if b != 0:
                rows.append(dict(drug=d, ic=c, coef=float(b)))
    return pd.DataFrame(rows)
