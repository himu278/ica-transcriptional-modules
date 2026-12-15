"""Figures (saved as PDF + PNG)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .models import MODEL_LABELS

SHOW = ["tissue_only", "enet", "ridge", "pcr_cv", "pls_cv", "spc", "pc_lasso",
        "icr_lasso", "icr_stabrel", "icr_external"]
ICA_MODELS = {"icr_lasso", "icr_stabrel", "icr_external"}


def _save(fig, fig_dir, name):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_rho_by_model(dm, fig_dir):
    """Per-drug Spearman rho for each model, random CV vs leave-one-lineage-out."""
    schemes = [s for s in ["random", "lolo"] if s in dm.scheme.unique()]
    fig, axes = plt.subplots(1, len(schemes), figsize=(5.2 * len(schemes), 4.2), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], schemes):
        g = dm[dm.scheme == s]
        models = [m for m in SHOW if m in g.model.unique()]
        for i, m in enumerate(models):
            v = g[g.model == m]["spearman"].to_numpy()
            col = "tab:red" if m in ICA_MODELS else ("tab:blue" if m == "enet" else "0.45")
            ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.15, .15, len(v)), v,
                       s=12, alpha=.6, color=col)
            ax.hlines(np.nanmedian(v), i - .3, i + .3, color="k", lw=2)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=60, ha="right", fontsize=8)
        ax.set_title({"random": "Random 5-fold CV", "lolo": "Leave-one-lineage-out"}[s])
        ax.grid(axis="y", alpha=.3)
    axes[0][0].set_ylabel("Spearman ρ (pooled out-of-fold)")
    _save(fig, fig_dir, "fig1_rho_by_model")


def fig_delta_vs_enet(dm, fig_dir):
    schemes = [s for s in ["random", "lolo"] if s in dm.scheme.unique()]
    models = [m for m in SHOW if m != "enet" and m in dm.model.unique()]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    w = 0.38
    for j, s in enumerate(schemes):
        piv = dm[dm.scheme == s].pivot(index="drug", columns="model", values="spearman")
        data = [(piv[m] - piv["enet"]).dropna().to_numpy() for m in models]
        ax.boxplot(data, positions=np.arange(len(models)) + (j - .5) * w, widths=w * .9,
                   patch_artist=True, boxprops=dict(facecolor=["#9ecae1", "#fdae6b"][j]),
                   medianprops=dict(color="k"), showfliers=False)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Δρ vs elastic net")
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=c) for c in ["#9ecae1", "#fdae6b"][:len(schemes)]],
              schemes, fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=.3)
    _save(fig, fig_dir, "fig2_delta_vs_enet")


def fig_stability(ica, fig_dir):
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.bar(np.arange(1, len(ica.stability_) + 1), ica.stability_, color="tab:purple")
    ax.set_xlabel("Independent component (sorted by stability)")
    ax.set_ylabel("Stability index $I_q$")
    ax.grid(axis="y", alpha=.3)
    _save(fig, fig_dir, "fig3_ic_stability")


def fig_identity(pred, fig_dir):
    p = pred[pred.model.isin(["pcr_k", "icr_k"])]
    piv = p.pivot_table(index=["drug", "scheme", "repeat", "fold", "ModelID"], columns="model", values="yhat")
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    ax.scatter(piv["pcr_k"], piv["icr_k"], s=3, alpha=.3)
    lim = [np.nanmin(piv.values), np.nanmax(piv.values)]
    ax.plot(lim, lim, "k--", lw=.8)
    ax.set_xlabel("PCR(k) prediction")
    ax.set_ylabel("ICR(all k ICs) prediction")
    ax.set_title(f"max |diff| = {np.nanmax(np.abs(piv['pcr_k'] - piv['icr_k'])):.1e}", fontsize=9)
    _save(fig, fig_dir, "fig4_identity_pcr_icr")


def fig_conformal(conf, fig_dir, alpha=0.10):
    if conf.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, s in zip(axes, ["random", "lolo"]):
        g = conf[conf.scheme == s]
        models = sorted(g.model.unique())
        ax.boxplot([g[g.model == m]["coverage"] for m in models], showfliers=True)
        ax.set_xticks(range(1, len(models) + 1))
        ax.set_xticklabels([MODEL_LABELS[m] for m in models], fontsize=8)
        ax.axhline(1 - alpha, color="r", ls="--", lw=.8)
        ax.set_title({"random": "Random CV", "lolo": "Per held-out lineage"}[s], fontsize=9)
        ax.set_ylabel("Empirical coverage")
    _save(fig, fig_dir, "fig5_conformal_coverage")
