"""Loading and joining GDSC2 drug response with DepMap expression, plus a synthetic generator.

Join key: GDSC2 ``SANGER_MODEL_ID``  <->  DepMap ``Model.csv`` column ``SangerModelID``.
Fallback key: GDSC2 ``COSMIC_ID`` <-> DepMap ``COSMICID``.
"""
from dataclasses import dataclass
from pathlib import Path
import logging
import re

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

GDSC_FILE = "GDSC2_fitted_dose_response_27Oct23.xlsx"
EXPR_FILE = "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
MODEL_FILE = "Model.csv"


@dataclass
class Dataset:
    expr: pd.DataFrame        # all DepMap lines x genes (log2(TPM+1)); pool for external ICA
    meta: pd.DataFrame        # index ModelID; column 'lineage'
    resp: pd.DataFrame        # ModelID x drug (response values; NaN where untested)
    drug_info: pd.DataFrame   # drug-level info (n lines, pathway, target, extrapolation rate)


# ----------------------------------------------------------------------------- loaders
def load_expression(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "ModelID" in df.columns:                       # newer DepMap layout
        if "IsDefaultEntryForModel" in df.columns:
            df = df[df["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true", "1"])]
        drop = [c for c in df.columns if not re.search(r"\(\d+\)$", str(c)) and c != "ModelID"]
        df = df.drop(columns=drop).set_index("ModelID")
    else:                                             # 24Q2 layout: first column = ModelID
        df = df.set_index(df.columns[0])
    df.index.name = "ModelID"
    df.columns = [re.sub(r"\s*\(\d+\)$", "", str(c)) for c in df.columns]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
    df = df[~df.index.duplicated()]
    return df.astype(np.float32)


def load_models(path: Path) -> pd.DataFrame:
    m = pd.read_csv(path)
    keep = [c for c in ["ModelID", "SangerModelID", "COSMICID", "OncotreeLineage",
                        "OncotreePrimaryDisease", "CellLineName"] if c in m.columns]
    m = m[keep].set_index("ModelID")
    m["lineage"] = m.get("OncotreeLineage", pd.Series(index=m.index, dtype=object)).fillna("Unknown")
    return m


def load_gdsc(path: Path) -> pd.DataFrame:
    g = pd.read_excel(path)
    g["DRUG_NAME"] = g["DRUG_NAME"].astype(str).str.strip()
    return g


# ----------------------------------------------------------------------------- build
def build_dataset(data_dir: Path, drugs, response="LN_IC50", min_lines=400) -> Dataset:
    data_dir = Path(data_dir)
    expr = load_expression(data_dir / EXPR_FILE)
    models = load_models(data_dir / MODEL_FILE)
    gdsc = load_gdsc(data_dir / GDSC_FILE)
    log.info("expression %s, models %s, GDSC2 rows %d", expr.shape, models.shape, len(gdsc))

    # map GDSC rows -> DepMap ModelID
    sid2mid = models.reset_index().dropna(subset=["SangerModelID"]).drop_duplicates("SangerModelID") \
        .set_index("SangerModelID")["ModelID"]
    gdsc["ModelID"] = gdsc["SANGER_MODEL_ID"].map(sid2mid)
    if "COSMICID" in models.columns:
        cos = models.reset_index().dropna(subset=["COSMICID"])
        cos2mid = cos.assign(COSMICID=cos["COSMICID"].astype(int)).drop_duplicates("COSMICID") \
            .set_index("COSMICID")["ModelID"]
        miss = gdsc["ModelID"].isna()
        gdsc.loc[miss, "ModelID"] = gdsc.loc[miss, "COSMIC_ID"].map(cos2mid)
    gdsc = gdsc.dropna(subset=["ModelID"])
    gdsc = gdsc[gdsc["ModelID"].isin(expr.index)]

    lower = {d.lower(): d for d in gdsc["DRUG_NAME"].unique()}
    cols, info = {}, []
    for d in drugs:
        name = lower.get(d.lower())
        if name is None:
            log.warning("drug %r not found in GDSC2 - skipped", d)
            continue
        sub = gdsc[gdsc["DRUG_NAME"] == name]
        best_id = sub.groupby("DRUG_ID")["ModelID"].nunique().idxmax()   # duplicate DRUG_IDs
        sub = sub[sub["DRUG_ID"] == best_id]
        y = sub.groupby("ModelID")[response].mean()
        extrap = np.nan
        if response == "LN_IC50" and "MAX_CONC" in sub.columns:
            extrap = float((sub["LN_IC50"] > np.log(sub["MAX_CONC"])).mean())
        if len(y) < min_lines:
            log.warning("drug %s has %d lines < %d - skipped", name, len(y), min_lines)
            continue
        cols[name] = y
        info.append(dict(drug=name, drug_id=int(best_id), n_lines=len(y),
                         target=sub["PUTATIVE_TARGET"].iloc[0] if "PUTATIVE_TARGET" in sub else "",
                         pathway=sub["PATHWAY_NAME"].iloc[0] if "PATHWAY_NAME" in sub else "",
                         frac_ic50_above_max_conc=extrap))
    resp = pd.DataFrame(cols)
    meta = models.reindex(expr.index)[["lineage"]].fillna({"lineage": "Unknown"})
    return Dataset(expr=expr, meta=meta, resp=resp, drug_info=pd.DataFrame(info))


# ----------------------------------------------------------------------------- synthetic
def make_synthetic(n_lines=360, n_unlabeled=140, p=800, k_true=8, n_lineages=6,
                   n_drugs=3, noise=0.5, seed=0) -> Dataset:
    """Synthetic expression = A S^T + noise with heavy-tailed (Laplace) gene modules S.

    Response depends on a LOW-variance module (index 0) and one high-variance module,
    the setting where variance-ordered PCA truncation can discard the relevant signal.
    """
    rng = np.random.default_rng(seed)
    n = n_lines + n_unlabeled
    S = rng.laplace(size=(p, k_true))                      # metagenes, non-Gaussian over genes
    amp = np.linspace(3.0, 0.6, k_true)[::-1]              # module 0 has the smallest amplitude
    lineage = rng.integers(0, n_lineages, size=n)
    shift = rng.normal(scale=1.0, size=(n_lineages, k_true))
    A = (rng.normal(size=(n, k_true)) + 0.7 * shift[lineage]) * amp
    X = A @ S.T / np.sqrt(k_true) + noise * rng.normal(size=(n, p))
    ids = [f"SYN-{i:05d}" for i in range(n)]
    expr = pd.DataFrame(X.astype(np.float32), index=pd.Index(ids, name="ModelID"),
                        columns=[f"G{j}" for j in range(p)])
    meta = pd.DataFrame({"lineage": [f"L{l}" for l in lineage]}, index=expr.index)
    Az = (A - A.mean(0)) / A.std(0)
    resp = {}
    for d in range(n_drugs):
        y = 1.0 * Az[:, 0] + 0.5 * Az[:, (d + 3) % k_true] + 0.6 * rng.normal(size=n)
        resp[f"Drug{d}"] = pd.Series(y[:n_lines], index=ids[:n_lines])
    resp = pd.DataFrame(resp)
    info = pd.DataFrame([dict(drug=c, drug_id=i, n_lines=n_lines, target="synthetic", pathway="synthetic",
                              frac_ic50_above_max_conc=np.nan) for i, c in enumerate(resp.columns)])
    ds = Dataset(expr=expr, meta=meta, resp=resp, drug_info=info)
    ds.true_S = S                                           # for tests
    return ds
