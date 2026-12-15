"""Model families. Each family shares its unsupervised preprocessing and returns several
models' predictions at once:  fit_predict(Xtr, ytr, mtr, Xte, mte, ctx) -> {name: yhat}.

Rules (leakage control):
* Unsupervised steps (top-variance gene filter, scaling, PCA, ICA) are fit on the OUTER
  training data only (or on the unlabeled pool minus excluded lines for ICR-external).
* Every step that uses y (penalties, k, gene screening, IC ranking) is tuned by inner CV
  on the outer training data.
"""
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .ica import StabilizedICA


# ----------------------------------------------------------------------------- helpers
class GenePrep:
    """Top-variance gene filter + centring (and, if scale=True, unit-variance scaling),
    fit on training rows.

    scale=True  : penalized gene-level models (elastic net, ridge, PLS, supervised PCs).
    scale=False : latent-factor models (PCA, ICA). Unit-variance scaling of genes divides each
                  gene by the norm of its weights across modules, which destroys the
                  heavy-tailed (non-Gaussian) distribution of gene weights that ICA needs to
                  identify modules (demonstrated in results/simulation). Transcriptomic ICA is
                  therefore run on centred, unscaled log2(TPM+1), the usual practice."""

    def __init__(self, n_genes, scale=True):
        self.n_genes = n_genes
        self.scale = scale

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        v = X.var(axis=0)
        self.idx_ = np.sort(np.argsort(v)[::-1][: min(self.n_genes, X.shape[1])])
        self.scaler_ = StandardScaler(with_std=self.scale).fit(X[:, self.idx_])
        return self

    def transform(self, X):
        return self.scaler_.transform(np.asarray(X, dtype=float)[:, self.idx_])


def _kf(cfg, seed):
    return KFold(cfg.inner_folds, shuffle=True, random_state=seed)


def _ols_cv_select(F, y, grid, cv, rank_fn=None):
    """Choose the number m of leading columns of F (optionally re-ranked by rank_fn on
    the inner-training rows) by inner CV; returns best m."""
    scores = {m: [] for m in grid}
    for tr, va in cv.split(F):
        order = rank_fn(F[tr], y[tr]) if rank_fn else np.arange(F.shape[1])
        for m in grid:
            cols = order[:m]
            lr = LinearRegression().fit(F[tr][:, cols], y[tr])
            scores[m].append(np.mean((lr.predict(F[va][:, cols]) - y[va]) ** 2))
    return min(grid, key=lambda m: np.mean(scores[m]))


# ----------------------------------------------------------------------------- families
class TissueFamily:
    names = ("tissue_only",)

    def __init__(self, cfg):
        self.cfg = cfg

    def fit_predict(self, Xtr, ytr, mtr, Xte, mte, ctx):
        enc = OneHotEncoder(handle_unknown="ignore").fit(mtr[["lineage"]])
        r = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(enc.transform(mtr[["lineage"]]), ytr)
        return {"tissue_only": r.predict(enc.transform(mte[["lineage"]]))}


class GeneFamily:
    names = ("enet", "ridge")

    def __init__(self, cfg):
        self.cfg = cfg

    def fit_predict(self, Xtr, ytr, mtr, Xte, mte, ctx):
        prep = GenePrep(self.cfg.n_genes).fit(Xtr)
        A, B = prep.transform(Xtr), prep.transform(Xte)
        en = ElasticNetCV(l1_ratio=[0.2, 0.5, 0.9], alphas=20, cv=_kf(self.cfg, ctx["seed"]),
                          max_iter=5000, tol=1e-2, selection="random",
                          random_state=ctx["seed"]).fit(A, ytr)
        rg = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(A, ytr)
        self.enet_ = en
        return {"enet": en.predict(B), "ridge": rg.predict(B)}


class PCAFamily:
    names = ("pcr_cv", "pcr_k", "pc_lasso")

    def __init__(self, cfg):
        self.cfg = cfg

    def fit_predict(self, Xtr, ytr, mtr, Xte, mte, ctx):
        cfg = self.cfg
        prep = GenePrep(cfg.n_genes, scale=False).fit(Xtr)
        A, B = prep.transform(Xtr), prep.transform(Xte)
        kmax = min(max(max(cfg.k_grid), cfg.k_ica), A.shape[0] - 1)
        mu = A.mean(0)
        _, _, Vt = np.linalg.svd(A - mu, full_matrices=False)
        V = Vt[:kmax].T
        Ftr, Fte = (A - mu) @ V, (B - mu) @ V
        grid = [k for k in cfg.k_grid if k <= kmax]
        k_best = _ols_cv_select(Ftr, ytr, grid, _kf(cfg, ctx["seed"]))
        out = {}
        out["pcr_cv"] = LinearRegression().fit(Ftr[:, :k_best], ytr).predict(Fte[:, :k_best])
        k = min(cfg.k_ica, kmax)
        out["pcr_k"] = LinearRegression().fit(Ftr[:, :k], ytr).predict(Fte[:, :k])
        sc = StandardScaler().fit(Ftr)
        las = LassoCV(alphas=50, cv=_kf(cfg, ctx["seed"]), max_iter=10000).fit(sc.transform(Ftr), ytr)
        out["pc_lasso"] = las.predict(sc.transform(Fte))
        self.k_best_ = k_best
        return out


class PLSFamily:
    names = ("pls_cv",)

    def __init__(self, cfg):
        self.cfg = cfg

    def fit_predict(self, Xtr, ytr, mtr, Xte, mte, ctx):
        prep = GenePrep(self.cfg.n_genes).fit(Xtr)
        A, B = prep.transform(Xtr), prep.transform(Xte)
        grid = [c for c in self.cfg.pls_grid if c < A.shape[0]]
        gs = GridSearchCV(PLSRegression(scale=False), {"n_components": grid},
                          cv=_kf(self.cfg, ctx["seed"]), scoring="neg_mean_squared_error").fit(A, ytr)
        return {"pls_cv": np.ravel(gs.predict(B))}


class SupervisedPCFamily:
    """Bair, Hastie, Paul & Tibshirani (2006): screen genes by |corr(gene, y)|, keep top m,
    regress y on the first c principal components of the screened genes. (m, c) by inner CV."""
    names = ("spc",)

    def __init__(self, cfg):
        self.cfg = cfg

    @staticmethod
    def _fit(A, y, m, c):
        Ac = A - A.mean(0)
        yc = y - y.mean()
        score = np.abs(Ac.T @ yc) / (np.linalg.norm(Ac, axis=0) * np.linalg.norm(yc) + 1e-12)
        g = np.argsort(score)[::-1][:m]
        mu = A[:, g].mean(0)
        _, _, Vt = np.linalg.svd(A[:, g] - mu, full_matrices=False)
        V = Vt[:c].T
        lr = LinearRegression().fit((A[:, g] - mu) @ V, y)
        return g, mu, V, lr

    def fit_predict(self, Xtr, ytr, mtr, Xte, mte, ctx):
        cfg = self.cfg
        prep = GenePrep(cfg.n_genes).fit(Xtr)
        A, B = prep.transform(Xtr), prep.transform(Xte)
        grid = [(m, c) for m in cfg.spc_m_grid if m <= A.shape[1] for c in cfg.spc_c_grid]
        err = {gc: [] for gc in grid}
        for tr, va in _kf(cfg, ctx["seed"]).split(A):
            for m, c in grid:
                g, mu, V, lr = self._fit(A[tr], ytr[tr], m, c)
                err[(m, c)].append(np.mean((lr.predict((A[va][:, g] - mu) @ V) - ytr[va]) ** 2))
        m, c = min(grid, key=lambda gc: np.mean(err[gc]))
        g, mu, V, lr = self._fit(A, ytr, m, c)
        return {"spc": lr.predict((B[:, g] - mu) @ V)}


def _stab_rel_rank(stability):
    """Ranking for ICR-stabrel: Iq stability x |corr(IC score, y)| on given rows."""
    st = np.clip(stability, 0, None)

    def rank(F, y):
        Fc, yc = F - F.mean(0), y - y.mean()
        r = np.abs(Fc.T @ yc) / (np.linalg.norm(Fc, axis=0) * np.linalg.norm(yc) + 1e-12)
        return np.argsort(st * r)[::-1]
    return rank


class ICAFamily:
    """In-fold stabilized ICA on the training lines.
    icr_k      : OLS on all k IC scores (must equal pcr_k; identity check)
    icr_lasso  : lasso selection on IC scores
    icr_stabrel: rank ICs by stability x relevance, number kept by inner CV (proposed)"""
    names = ("icr_k", "icr_lasso", "icr_stabrel")

    def __init__(self, cfg):
        self.cfg = cfg

    def fit_predict(self, Xtr, ytr, mtr, Xte, mte, ctx):
        cfg = self.cfg
        prep = GenePrep(cfg.n_genes, scale=False).fit(Xtr)
        A, B = prep.transform(Xtr), prep.transform(Xte)
        k = min(cfg.k_ica, A.shape[0] - 1)
        ica = StabilizedICA(k, n_runs=cfg.ica_runs,
                            random_state=ctx["seed"] + getattr(cfg, "ica_seed_offset", 0)).fit(A)
        Ftr, Fte = ica.transform(A), ica.transform(B)
        out = {"icr_k": LinearRegression().fit(Ftr, ytr).predict(Fte)}
        sc = StandardScaler().fit(Ftr)
        Ztr, Zte = sc.transform(Ftr), sc.transform(Fte)
        las = LassoCV(alphas=50, cv=_kf(cfg, ctx["seed"]), max_iter=10000).fit(Ztr, ytr)
        out["icr_lasso"] = las.predict(Zte)
        rank = _stab_rel_rank(ica.stability_)
        grid = [m for m in cfg.stabrel_m_grid if m <= k]
        m = _ols_cv_select(Ztr, ytr, grid, _kf(cfg, ctx["seed"]), rank_fn=rank)
        cols = rank(Ztr, ytr)[:m]
        out["icr_stabrel"] = LinearRegression().fit(Ztr[:, cols], ytr).predict(Zte[:, cols])
        self.ica_, self.lasso_, self.stabrel_cols_, self.prep_ = ica, las, cols, prep
        return out


class ICAExternalFamily:
    """Stabilized ICA learned on the UNLABELED DepMap pool (all lines with expression),
    excluding every line in ctx['exclude_ids'] (test fold, or the whole held-out lineage).
    Using extra unlabeled lines changes the subspace, so this is not a rotation of PCR(k)."""
    names = ("icr_external",)

    def __init__(self, cfg, pool: pd.DataFrame, pool_meta: pd.DataFrame):
        self.cfg, self.pool, self.pool_meta = cfg, pool, pool_meta

    def fit_predict(self, Xtr, ytr, mtr, Xte, mte, ctx):
        cfg = self.cfg
        P = self.pool.loc[~self.pool.index.isin(ctx["exclude_ids"])].to_numpy(dtype=float)
        prep = GenePrep(cfg.n_genes, scale=False).fit(P)
        ica = StabilizedICA(cfg.k_ica, n_runs=cfg.ica_runs, random_state=ctx["seed"]).fit(prep.transform(P))
        Ftr, Fte = ica.transform(prep.transform(Xtr)), ica.transform(prep.transform(Xte))
        sc = StandardScaler().fit(Ftr)
        las = LassoCV(alphas=50, cv=_kf(cfg, ctx["seed"]), max_iter=10000).fit(sc.transform(Ftr), ytr)
        return {"icr_external": las.predict(sc.transform(Fte))}


class NonlinearFamily:
    """Nonlinear learners on three representations of the same training data:
    genes (top-variance, standardized), the k PC scores and the k stabilized-IC scores.

    Unlike OLS, tree ensembles are NOT invariant to rotations of the feature space, so the
    identity ICR(all k) = PCR(k) does not hold for them: the ICA rotation can
    change nonlinear predictions even without component selection. rf_pc vs rf_ic (and
    gb_pc vs gb_ic) tests exactly this; rf_genes is the gene-level nonlinear baseline."""
    names = ("rf_genes", "rf_pc", "rf_ic", "gb_pc", "gb_ic")

    def __init__(self, cfg):
        self.cfg = cfg

    def _rf(self, seed):
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=500, max_features="sqrt", min_samples_leaf=5,
                                     n_jobs=1, random_state=seed)

    def _gb(self, seed):
        from sklearn.ensemble import HistGradientBoostingRegressor
        # early stopping on an internal 10% validation split: the only tuning, no outer-test use
        return HistGradientBoostingRegressor(learning_rate=0.05, max_iter=500, max_leaf_nodes=15,
                                             min_samples_leaf=10, l2_regularization=1.0,
                                             early_stopping=True, validation_fraction=0.1,
                                             random_state=seed)

    def fit_predict(self, Xtr, ytr, mtr, Xte, mte, ctx):
        cfg, seed = self.cfg, ctx["seed"]
        out = {}
        gp = GenePrep(cfg.n_genes, scale=True).fit(Xtr)
        out["rf_genes"] = self._rf(seed).fit(gp.transform(Xtr), ytr).predict(gp.transform(Xte))
        prep = GenePrep(cfg.n_genes, scale=False).fit(Xtr)
        A, B = prep.transform(Xtr), prep.transform(Xte)
        k = min(cfg.k_ica, A.shape[0] - 1)
        mu = A.mean(0)
        _, _, Vt = np.linalg.svd(A - mu, full_matrices=False)
        V = Vt[:k].T
        Ptr, Pte = (A - mu) @ V, (B - mu) @ V
        ica = StabilizedICA(k, n_runs=cfg.ica_runs, random_state=seed).fit(A)
        Itr, Ite = ica.transform(A), ica.transform(B)
        out["rf_pc"] = self._rf(seed).fit(Ptr, ytr).predict(Pte)
        out["rf_ic"] = self._rf(seed).fit(Itr, ytr).predict(Ite)
        out["gb_pc"] = self._gb(seed).fit(Ptr, ytr).predict(Pte)
        out["gb_ic"] = self._gb(seed).fit(Itr, ytr).predict(Ite)
        return out


def varimax(Phi, gamma=1.0, q=100, tol=1e-6):
    """Varimax rotation of a loading matrix Phi (p x k); returns the rotation R (k x k)."""
    p, k = Phi.shape
    R = np.eye(k)
    d = 0
    for _ in range(q):
        L = Phi @ R
        u, s, vh = np.linalg.svd(Phi.T @ (L ** 3 - (gamma / p) * L @ np.diag(np.sum(L ** 2, axis=0))))
        R = u @ vh
        d_old, d = d, np.sum(s)
        if d_old != 0 and d / d_old < 1 + tol:
            break
    return R


class RotationFamily:
    """Lasso on PC scores after a varimax rotation of the PC loadings: a non-ICA rotation that
    also favours sparse/heavy-tailed loadings (cf. Rohe & Zeng 2023). Compares selection in
    three bases of the same k-dimensional subspace: PCs (pc_lasso), varimax (vmx_lasso),
    ICs (icr_lasso)."""
    names = ("vmx_lasso",)

    def __init__(self, cfg):
        self.cfg = cfg

    def fit_predict(self, Xtr, ytr, mtr, Xte, mte, ctx):
        cfg = self.cfg
        prep = GenePrep(cfg.n_genes, scale=False).fit(Xtr)
        A, B = prep.transform(Xtr), prep.transform(Xte)
        k = min(cfg.k_ica, A.shape[0] - 1)
        mu = A.mean(0)
        _, _, Vt = np.linalg.svd(A - mu, full_matrices=False)
        V = Vt[:k].T
        R = varimax(V)
        Ftr, Fte = (A - mu) @ V @ R, (B - mu) @ V @ R
        sc = StandardScaler().fit(Ftr)
        las = LassoCV(alphas=50, cv=_kf(cfg, ctx["seed"]), max_iter=10000).fit(sc.transform(Ftr), ytr)
        return {"vmx_lasso": las.predict(sc.transform(Fte))}


class MatchedExtraFamily:
    """Additional same-subspace and reviewer-requested baselines (update 29).

    pc_lasso_k  lasso on exactly the k PC scores that ICA rotates (same subspace as icr_lasso;
                the fair comparator for ICA selection).
    pca_enet    elastic net on the first 50 PC scores (the best pipeline in Eckhart et al. 2024).
    spca_lasso  lasso on k sparse-PCA scores (sklearn MiniBatchSparsePCA on the top 2000 genes);
                another unsupervised basis that favours sparse loadings."""
    names = ("pc_lasso_k", "pca_enet", "spca_lasso")

    def __init__(self, cfg):
        self.cfg = cfg

    def fit_predict(self, Xtr, ytr, mtr, Xte, mte, ctx):
        from sklearn.decomposition import MiniBatchSparsePCA
        from sklearn.linear_model import ElasticNetCV
        cfg, seed = self.cfg, ctx["seed"]
        out = {}
        prep = GenePrep(cfg.n_genes, scale=False).fit(Xtr)
        A, B = prep.transform(Xtr), prep.transform(Xte)
        mu = A.mean(0)
        _, _, Vt = np.linalg.svd(A - mu, full_matrices=False)
        k = min(cfg.k_ica, A.shape[0] - 1)
        k50 = min(50, A.shape[0] - 1)
        Ptr, Pte = (A - mu) @ Vt[:k50].T, (B - mu) @ Vt[:k50].T
        sc = StandardScaler().fit(Ptr[:, :k])
        las = LassoCV(alphas=50, cv=_kf(cfg, seed), max_iter=10000).fit(sc.transform(Ptr[:, :k]), ytr)
        out["pc_lasso_k"] = las.predict(sc.transform(Pte[:, :k]))
        sc50 = StandardScaler().fit(Ptr)
        en = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=30, cv=_kf(cfg, seed), max_iter=10000,
                          random_state=seed).fit(sc50.transform(Ptr), ytr)
        out["pca_enet"] = en.predict(sc50.transform(Pte))
        g = GenePrep(min(2000, cfg.n_genes), scale=False).fit(Xtr)
        Gtr, Gte = g.transform(Xtr), g.transform(Xte)
        gm = Gtr.mean(0)
        sp = MiniBatchSparsePCA(n_components=k, alpha=1.0, batch_size=50, max_iter=50,
                                random_state=seed).fit(Gtr - gm)
        Str, Ste = sp.transform(Gtr - gm), sp.transform(Gte - gm)
        sc2 = StandardScaler().fit(Str)
        las2 = LassoCV(alphas=50, cv=_kf(cfg, seed), max_iter=10000).fit(sc2.transform(Str), ytr)
        out["spca_lasso"] = las2.predict(sc2.transform(Ste))
        return out


def make_families(cfg, pool=None, pool_meta=None):
    if getattr(cfg, "model_set", "all") == "latent":
        return [GeneFamily(cfg), PCAFamily(cfg), ICAFamily(cfg)]
    if getattr(cfg, "model_set", "all") == "matched":
        return [GeneFamily(cfg), PCAFamily(cfg), PLSFamily(cfg), SupervisedPCFamily(cfg), ICAFamily(cfg),
                RotationFamily(cfg), MatchedExtraFamily(cfg)]
    if getattr(cfg, "model_set", "all") == "icaonly":
        return [PCAFamily(cfg), ICAFamily(cfg)]
    if getattr(cfg, "model_set", "all") == "sens":
        return [GeneFamily(cfg), PCAFamily(cfg), ICAFamily(cfg), MatchedExtraFamily(cfg)]
    if getattr(cfg, "model_set", "all") == "rotation":
        return [GeneFamily(cfg), PCAFamily(cfg), PLSFamily(cfg), ICAFamily(cfg), RotationFamily(cfg)]
    if getattr(cfg, "model_set", "all") == "nonlinear":
        return [GeneFamily(cfg), NonlinearFamily(cfg)]
    fams = [TissueFamily(cfg), GeneFamily(cfg), PCAFamily(cfg), PLSFamily(cfg),
            SupervisedPCFamily(cfg), ICAFamily(cfg)]
    if pool is not None:
        fams.append(ICAExternalFamily(cfg, pool, pool_meta))
    return fams


MODEL_LABELS = {
    "tissue_only": "Tissue only", "enet": "Elastic net (genes)", "ridge": "Ridge (genes)",
    "pcr_cv": "PCR (k by CV)", "pcr_k": "PCR (k fixed)", "pc_lasso": "Lasso on PC scores",
    "pls_cv": "PLS (CV)", "spc": "Supervised PCs", "icr_k": "ICR (all k ICs)",
    "icr_lasso": "ICR-lasso", "icr_stabrel": "ICR-stabrel (proposed)", "icr_external": "ICR-external",
    "vmx_lasso": "Lasso on varimax-rotated PC scores",
    "pc_lasso_k": "Lasso on the k PC scores", "pca_enet": "Elastic net on 50 PC scores",
    "spca_lasso": "Lasso on sparse-PCA scores",
    "rf_genes": "Random forest (genes)", "rf_pc": "Random forest (PC scores)",
    "rf_ic": "Random forest (IC scores)", "gb_pc": "Boosting (PC scores)", "gb_ic": "Boosting (IC scores)",
}
