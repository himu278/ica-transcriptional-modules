"""Sanity tests: span identity, source recovery, leakage-safe splits, pipeline smoke run."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from icadrug.config import Config  # noqa: E402
from icadrug.data import make_synthetic  # noqa: E402
from icadrug.evaluation import _exclude_ids, evaluate_drug, lolo_splits, random_splits  # noqa: E402
from icadrug.ica import StabilizedICA  # noqa: E402
from icadrug.models import ICAFamily, PCAFamily  # noqa: E402


@pytest.fixture(scope="module")
def ds():
    return make_synthetic(n_lines=200, n_unlabeled=60, p=300, k_true=6, n_drugs=1, seed=1)


def small_cfg(**kw):
    c = Config(n_genes=300, k_ica=6, ica_runs=5, k_grid=(2, 4, 6), stabrel_m_grid=(2, 4, 6),
               spc_m_grid=(25, 100), spc_c_grid=(1, 2), pls_grid=(2, 4), outer_folds=3,
               inner_folds=3, lolo_min_size=25, lolo_max_lineages=2)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def test_icr_all_equals_pcr(ds):
    """OLS on all k stabilized ICs == PCR(k): ICA is an invertible map of the top-k PCs."""
    cfg = small_cfg()
    X = ds.expr.iloc[:200].to_numpy(float)
    y = ds.resp.iloc[:, 0].to_numpy(float)
    tr, te = np.arange(150), np.arange(150, 200)
    ctx = dict(seed=0, exclude_ids=set())
    m = ds.meta.iloc[:200]
    p_pca = PCAFamily(cfg).fit_predict(X[tr], y[tr], m.iloc[tr], X[te], m.iloc[te], ctx)["pcr_k"]
    p_ica = ICAFamily(cfg).fit_predict(X[tr], y[tr], m.iloc[tr], X[te], m.iloc[te], ctx)["icr_k"]
    assert np.max(np.abs(p_pca - p_ica)) < 1e-6


def test_ica_scores_span_pc_scores(ds):
    X = ds.expr.to_numpy(float)
    ica = StabilizedICA(6, n_runs=5).fit(X)
    A = ica.transform(X)
    Xc = X - X.mean(0)
    U, D, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Xc @ Vt[:6].T
    coef, res, *_ = np.linalg.lstsq(P, A, rcond=None)
    assert np.allclose(P @ coef, A, atol=1e-6)


def test_recovers_planted_modules():
    d = make_synthetic(n_lines=400, n_unlabeled=0, p=2000, k_true=5, noise=0.2, seed=3)
    ica = StabilizedICA(5, n_runs=8).fit(d.expr.to_numpy(float))
    C = np.abs(np.corrcoef(ica.components_.T, d.true_S.T)[:5, 5:])
    assert C.max(axis=0).min() > 0.8           # every true metagene matched by some IC
    assert ica.stability_.max() > 0.5


def test_splits_and_exclusion(ds):
    lin = ds.meta["lineage"].to_numpy()[:200]
    for sp in lolo_splits(lin, 25):
        assert set(lin[sp["test"]]) == {sp["fold"]}
        assert sp["fold"] not in set(lin[sp["train"]])
        ids = ds.expr.index.to_numpy()[:200]
        ex = _exclude_ids(sp, ids, ds.meta)
        assert set(ids[sp["test"]]) <= ex
        assert set(ds.meta.index[ds.meta.lineage == sp["fold"]]) <= ex   # unlabeled lines too
    folds = list(random_splits(200, 5, 1, 0))
    assert sorted(np.concatenate([f["test"] for f in folds]).tolist()) == list(range(200))


def test_pipeline_smoke(ds):
    pred, conf = evaluate_drug(ds.resp.columns[0], ds, small_cfg())
    assert {"enet", "pcr_k", "icr_k", "icr_stabrel", "icr_external", "spc", "pls_cv"} <= set(pred.model)
    assert np.isfinite(pred.yhat).all()
    assert set(conf.model) == {"enet", "icr_lasso"}
    assert conf.coverage.between(0, 1).all()
