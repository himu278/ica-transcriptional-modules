"""Cross-validation schemes, metrics, split-conformal intervals and model comparison."""
import logging
import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.model_selection import KFold

from .models import make_families

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- splits
def random_splits(n, folds, repeats, seed):
    for r in range(repeats):
        for f, (tr, te) in enumerate(KFold(folds, shuffle=True, random_state=seed + r).split(np.arange(n))):
            yield dict(scheme="random", repeat=r, fold=str(f), train=tr, test=te)


def lolo_splits(lineage, min_size, max_lineages=0):
    """Leave-one-lineage-out over lineages with >= min_size lines (largest first)."""
    lineage = np.asarray(lineage)
    vc = pd.Series(lineage).value_counts()
    eligible = [l for l, c in vc.items() if c >= min_size and l != "Unknown"]
    if max_lineages:
        eligible = eligible[:max_lineages]
    for l in eligible:
        te = np.where(lineage == l)[0]
        tr = np.where(lineage != l)[0]
        yield dict(scheme="lolo", repeat=0, fold=str(l), train=tr, test=te)


def metrics(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    if len(y) < 3 or np.std(yhat) == 0 or np.std(y) == 0:
        return dict(spearman=np.nan, pearson=np.nan, rmse=float(np.sqrt(np.mean((y - yhat) ** 2))))
    return dict(spearman=spearmanr(y, yhat)[0], pearson=pearsonr(y, yhat)[0],
                rmse=float(np.sqrt(np.mean((y - yhat) ** 2))))


# ----------------------------------------------------------------------------- one drug
def _exclude_ids(split, ids, meta_all):
    """Lines the external-ICA pool must not see: test lines, plus (LOLO) all lines of the lineage."""
    test_ids = set(ids[split["test"]])
    if split["scheme"] == "lolo":
        test_ids |= set(meta_all.index[meta_all["lineage"] == split["fold"]])
    return test_ids


FAILURES = []   # filled by _evaluate_drug in each worker process


def evaluate_drug(drug, ds, cfg, use_external=True):
    """Run all model families under random CV and LOLO for one drug.
    Returns (predictions DataFrame, conformal DataFrame).
    sklearn ConvergenceWarnings (mostly from the smallest penalties on the CV path) are
    silenced here, inside the worker process, to keep the log readable."""
    from sklearn.exceptions import ConvergenceWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        FAILURES.clear()
        pred, conf = _evaluate_drug(drug, ds, cfg, use_external)
        pred.attrs["failures"] = list(FAILURES)
        return pred, conf


def _evaluate_drug(drug, ds, cfg, use_external=True):
    y_s = ds.resp[drug].dropna()
    ids = y_s.index.to_numpy()
    X = ds.expr.loc[ids].to_numpy(dtype=float)
    y = y_s.to_numpy(dtype=float)
    meta = ds.meta.loc[ids]
    fams = make_families(cfg, ds.expr if use_external else None, ds.meta)

    schemes = getattr(cfg, "schemes", ("random", "lolo"))
    splits = []
    if "random" in schemes:
        splits += list(random_splits(len(y), cfg.outer_folds, cfg.repeats, cfg.seed))
    if "lolo" in schemes:
        splits += list(lolo_splits(meta["lineage"].to_numpy(), cfg.lolo_min_size, cfg.lolo_max_lineages))
    rows, conf_rows = [], []
    for sp in splits:
        tr, te = sp["train"], sp["test"]
        ctx = dict(seed=cfg.seed, exclude_ids=_exclude_ids(sp, ids, ds.meta))
        for fam in fams:
            try:
                preds = fam.fit_predict(X[tr], y[tr], meta.iloc[tr], X[te], meta.iloc[te], ctx)
            except (np.linalg.LinAlgError, RuntimeError, ValueError) as e:
                # record the failure (with traceback) instead of stopping the whole run;
                # the failed models are reported in failures.csv and excluded for this fold
                import traceback
                FAILURES.append(dict(drug=drug, scheme=sp["scheme"], fold=sp["fold"],
                                     family=type(fam).__name__, error=repr(e),
                                     traceback=traceback.format_exc()))
                continue
            for name, yh in preds.items():
                rows.append(pd.DataFrame(dict(drug=drug, scheme=sp["scheme"], repeat=sp["repeat"],
                                              fold=sp["fold"], ModelID=ids[te],
                                              lineage=meta["lineage"].to_numpy()[te],
                                              y=y[te], model=name, yhat=yh)))
        if sp["repeat"] == 0:
            conf_rows += split_conformal(fams, cfg, X, y, meta, sp, ctx, drug)
        log.info("%s %s fold %s done", drug, sp["scheme"], sp["fold"])
    return pd.concat(rows, ignore_index=True), pd.DataFrame(conf_rows)


def split_conformal(fams, cfg, X, y, meta, sp, ctx, drug):
    """Split conformal: proper-train 75% / calibration 25% inside the outer training set."""
    rng = np.random.default_rng(cfg.seed)
    tr = rng.permutation(sp["train"])
    ncal = max(int(0.25 * len(tr)), 20)
    cal, prop = tr[:ncal], tr[ncal:]
    te = sp["test"]
    out = []
    want = set(cfg.conformal_models)
    for fam in fams:
        if not want & set(fam.names):
            continue
        both = np.concatenate([cal, te])
        try:
            preds = fam.fit_predict(X[prop], y[prop], meta.iloc[prop], X[both], meta.iloc[both], ctx)
        except (np.linalg.LinAlgError, RuntimeError, ValueError):
            continue
        for name in want & set(preds):
            yh = preds[name]
            res = np.abs(y[cal] - yh[:ncal])
            level = min(1.0, np.ceil((ncal + 1) * (1 - cfg.conformal_alpha)) / ncal)
            q = np.quantile(res, level, method="higher")
            cover = np.abs(y[te] - yh[ncal:]) <= q
            out.append(dict(drug=drug, scheme=sp["scheme"], fold=sp["fold"], model=name,
                            n_test=len(te), coverage=float(cover.mean()), width=float(2 * q)))
    return out


# ----------------------------------------------------------------------------- summaries
def drug_metrics(pred):
    """Per drug x scheme x model metrics on pooled out-of-fold predictions (averaged over repeats).

    For leave-one-lineage-out, pooled metrics also reward getting the *between-lineage* mean
    differences right. `spearman_within` is the mean over held-out lineages of the Spearman rho
    computed *inside* each lineage (ranking cell lines of an unseen tissue), the stricter measure."""
    out = []
    for (d, s, m, r), g in pred.groupby(["drug", "scheme", "model", "repeat"]):
        row = dict(drug=d, scheme=s, model=m, repeat=r, **metrics(g["y"], g["yhat"]))
        if s == "lolo":
            w = [metrics(f["y"], f["yhat"])["spearman"] for _, f in g.groupby("fold")]
            w = [v for v in w if np.isfinite(v)]
            row["spearman_within"] = float(np.mean(w)) if w else np.nan
        else:
            row["spearman_within"] = np.nan
        out.append(row)
    return pd.DataFrame(out).groupby(["drug", "scheme", "model"], as_index=False)[
        ["spearman", "spearman_within", "pearson", "rmse"]].mean()


def compare_models(dm, reference="enet", margin=0.02, metric="spearman"):
    """Across drugs: median rho, median delta vs reference, Wilcoxon (two-sided) and a
    one-sided non-inferiority Wilcoxon test of H0: delta <= -margin (Holm-adjusted too)."""
    rows = []
    dm = dm.dropna(subset=[metric])
    for s, gs in dm.groupby("scheme"):
        piv = gs.pivot(index="drug", columns="model", values=metric)
        for m in piv.columns:
            d = (piv[m] - piv[reference]).dropna()
            row = dict(scheme=s, model=m, n_drugs=len(d), median_rho=piv[m].median(),
                       median_delta_vs_ref=d.median() if len(d) else np.nan)
            if m != reference and len(d) >= 5 and np.any(d != 0):
                row["p_wilcoxon"] = wilcoxon(d).pvalue
                row["p_noninferior"] = wilcoxon(d + margin, alternative="greater").pvalue
            rows.append(row)
    out = pd.DataFrame(rows)
    # Holm correction across models within each CV scheme (family = all comparisons vs reference)
    for col in ["p_wilcoxon", "p_noninferior"]:
        if col in out:
            out[col + "_holm"] = np.nan
            for s_, idx in out.groupby("scheme").groups.items():
                pv = out.loc[idx, col].dropna()
                if len(pv):
                    order = pv.sort_values().index
                    m = len(pv)
                    adj = np.maximum.accumulate(np.minimum((m - np.arange(m)) * pv.loc[order].to_numpy(), 1.0))
                    out.loc[order, col + "_holm"] = adj
    return out.sort_values(["scheme", "median_rho"], ascending=[True, False])


def identity_check(pred):
    """max |yhat_pcr_k - yhat_icr_k| per drug/scheme: should be ~0 (span identity)."""
    p = pred[pred.model.isin(["pcr_k", "icr_k"])]
    piv = p.pivot_table(index=["drug", "scheme", "repeat", "fold", "ModelID"], columns="model", values="yhat")
    diff = (piv["pcr_k"] - piv["icr_k"]).abs()
    return diff.groupby(level=["drug", "scheme"]).agg(["max", "mean"]).reset_index() \
        .rename(columns={"max": "max_abs_diff", "mean": "mean_abs_diff"})
