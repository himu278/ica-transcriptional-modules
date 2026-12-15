"""Stabilized (Icasso-style) ICA with independence over GENES.

Orientation: X is (cell lines n) x (genes p), column-centered with training means.
Let X_c = U D V^T. ICA is run on Z = sqrt(p) * V_k (p x k), i.e. the genes are the
"samples" and the k leading gene-loading vectors are the mixtures. FastICA (no extra
whitening, Z^T Z / p = I) returns metagenes S = Z W^T with W orthogonal.

Cell-line scores ("metasamples") are obtained by least squares on the metagenes:
    a(x) = pinv(S) (x - mean)     ->   a(x) = W V_k^T (x - mean) / sqrt(p).
Hence a(x) is an invertible linear map of the top-k PC scores V_k^T (x - mean), so
OLS on all k ICA scores gives exactly the same predictions as PCR(k). This identity is
checked in tests/ and on the real data. ICA can therefore only change predictions via
(a) selecting a subset of components, (b) learning components on other (unlabeled) data,
or (c) a different (non-variance) reduction. Stabilization: FastICA is repeated with
different seeds, components are clustered by |correlation|, the centrotype of each
cluster is kept, and an Icasso-type stability index Iq = mean intra-cluster similarity -
mean extra-cluster similarity is reported.
"""
import warnings

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import skew
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning


class StabilizedICA(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=30, n_runs=20, fun="logcosh", max_iter=1000, tol=1e-4,
                 random_state=0):
        self.n_components = n_components
        self.n_runs = n_runs
        self.fun = fun
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        _, _, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        k = min(self.n_components, Vt.shape[0])
        p = Vt.shape[1]
        Z = np.sqrt(p) * Vt[:k].T                              # p x k, white over genes
        rng = np.random.RandomState(self.random_state)
        runs = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for _ in range(self.n_runs):
                ica = FastICA(whiten=False, fun=self.fun, max_iter=self.max_iter,
                              tol=self.tol, random_state=rng.randint(2**31 - 1))
                try:
                    Sr = ica.fit_transform(Z)
                except (np.linalg.LinAlgError, ValueError):   # rare numerical failure of one run
                    continue
                if np.all(np.isfinite(Sr)) and np.all(Sr.std(axis=0) > 0):   # drop failed runs
                    runs.append(Sr)
        if not runs:
            raise RuntimeError("all FastICA runs failed (non-finite output)")
        self.n_runs_used_ = len(runs)
        allS = np.hstack(runs)                                  # p x (k * runs)
        sim = np.abs(np.corrcoef(allS.T))
        np.fill_diagonal(sim, 1.0)
        dist = np.clip(1.0 - sim, 0, None)
        np.fill_diagonal(dist, 0.0)
        labels = fcluster(linkage(squareform(dist, checks=False), method="average"),
                          t=k, criterion="maxclust")
        cents, iq, sizes = [], [], []
        for c in np.unique(labels):
            idx = np.where(labels == c)[0]
            out = np.where(labels != c)[0]
            sub = sim[np.ix_(idx, idx)]
            cents.append(idx[np.argmax(sub.sum(axis=1))])
            intra = (sub.sum() - len(idx)) / (len(idx) * (len(idx) - 1)) if len(idx) > 1 else 0.0
            extra = sim[np.ix_(idx, out)].mean() if len(out) else 0.0
            iq.append(intra - extra)
            sizes.append(len(idx))
        S = allS[:, cents]
        S = S * np.sign(skew(S, axis=0))                        # heavy tail positive
        order = np.argsort(iq)[::-1]
        self.components_ = S[:, order]                          # p x k metagenes
        self.stability_ = np.asarray(iq)[order]
        self.cluster_sizes_ = np.asarray(sizes)[order]
        sv = np.linalg.svd(self.components_, compute_uv=False)
        if sv[-1] <= 1e-8 * sv[0]:
            # centrotypes nearly collinear (can happen for large k): fall back to the single
            # FastICA run whose components are most similar to the centrotypes; it spans
            # span(V_k) exactly, so the ICR-PCR identity still holds.
            best = max(range(len(runs)), key=lambda r: np.abs(
                np.corrcoef(runs[r].T, self.components_.T)[:k, k:]).max(axis=0).mean())
            S = runs[best] * np.sign(skew(runs[best], axis=0))
            self.components_ = S[:, order]
            self.fallback_single_run_ = True
            sv = np.linalg.svd(self.components_, compute_uv=False)
        else:
            self.fallback_single_run_ = False
        self.pinv_ = np.linalg.pinv(self.components_)          # k x p
        self.condition_number_ = float(sv[0] / sv[-1])
        if self.condition_number_ > 1e6:
            warnings.warn("stabilized ICA centrotypes are nearly collinear (cond=%.2e)"
                          % self.condition_number_)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) @ self.pinv_.T                  # n x k metasample scores
