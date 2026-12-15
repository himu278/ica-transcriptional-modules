"""Reproduce every table and figure with one command.

    python scripts/run_all.py               # full analysis on real data (data/raw/)
    python scripts/run_all.py --quick       # 5 drugs, lighter settings (~minutes to an hour)
    python scripts/run_all.py --synthetic   # no download needed; demo / CI
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from icadrug import interpret, plots  # noqa: E402
from icadrug.config import Config  # noqa: E402
from icadrug.data import build_dataset, make_synthetic  # noqa: E402
from icadrug.evaluation import compare_models, drug_metrics, evaluate_drug, identity_check  # noqa: E402


def md(df, index=False):
    """Minimal markdown table (avoids an extra 'tabulate' dependency)."""
    df = df.reset_index() if index else df
    cols = [" / ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in df.columns]
    fmt = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--response", default="LN_IC50", choices=["LN_IC50", "AUC"])
    ap.add_argument("--drugs", nargs="*", default=None)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--k-ica", type=int, default=None, help="number of PCA/ICA components (default 30)")
    ap.add_argument("--models", default="all", choices=["all", "latent"],
                    help="'latent' = elastic net, ridge, PCA and ICA models only (for sensitivity runs)")
    ap.add_argument("--out", default=None, help="output root (default results/ or results/synthetic/); tables/ and figures/ go inside")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = Config.quick() if a.quick else Config()
    cfg.response, cfg.n_jobs = a.response, a.n_jobs
    if a.k_ica:
        cfg.k_ica = a.k_ica
        cfg.k_grid = tuple(sorted(set(cfg.k_grid) | {a.k_ica}))
        cfg.stabrel_m_grid = tuple(sorted(set(cfg.stabrel_m_grid) | {a.k_ica}))
    cfg.model_set = a.models
    if a.models == "latent":
        cfg.conformal_models = ()
    if a.drugs:
        cfg.drugs = a.drugs
    if a.synthetic:
        cfg.n_genes, cfg.k_ica, cfg.ica_runs, cfg.lolo_min_size = 600, 15, 8, 30
        cfg.k_grid, cfg.stabrel_m_grid, cfg.spc_m_grid = (2, 5, 10, 15), (2, 4, 8, 15), (25, 50, 100, 300)
        cfg.outer_folds, cfg.inner_folds = 5, 3
    sub = "synthetic" if a.synthetic else ""          # demo outputs go in a git-ignored subfolder
    out = Path(a.out) if a.out else ROOT / "results" / sub   # results/ (or results/synthetic/)
    tab = out / "tables"                                      # all CSV tables
    fig_dir = out / "figures"                                 # all figures (PDF + PNG)
    tab.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    ds = make_synthetic() if a.synthetic else build_dataset(ROOT / cfg.data_dir, cfg.drugs, cfg.response, cfg.min_lines)
    drugs = list(ds.resp.columns)
    if not drugs:
        sys.exit("No drugs available - check data/raw/ and drug names (see data/README.md).")
    ds.drug_info.to_csv(tab / "data_summary.csv", index=False)
    logging.info("drugs: %s | lines with expression: %d | genes: %d", drugs, len(ds.expr), ds.expr.shape[1])

    res = Parallel(n_jobs=cfg.n_jobs)(delayed(evaluate_drug)(d, ds, cfg) for d in drugs)
    fails = [f for r in res for f in r[0].attrs.get("failures", [])]
    if fails:
        pd.DataFrame(fails).to_csv(tab / "failures.csv", index=False)
        logging.warning("%d model-fold fits FAILED and were skipped; details in %s",
                        len(fails), tab / "failures.csv")
    pred = pd.concat([r[0] for r in res], ignore_index=True)
    conf = pd.concat([r[1] for r in res], ignore_index=True)
    pred.to_csv(tab / "predictions.csv.gz", index=False)
    conf.to_csv(tab / "conformal.csv", index=False)

    dm = drug_metrics(pred)
    dm.to_csv(tab / "metrics_by_drug.csv", index=False)
    comp = compare_models(dm, "enet", cfg.noninf_margin)
    comp.to_csv(tab / "model_comparison.csv", index=False)
    comp_w = compare_models(dm[dm.model != "tissue_only"], "enet", cfg.noninf_margin, metric="spearman_within")
    comp_w.to_csv(tab / "model_comparison_lolo_within.csv", index=False)
    ident = identity_check(pred)
    ident.to_csv(tab / "identity_check.csv", index=False)
    conf_sum = conf.groupby(["scheme", "model"])[["coverage", "width"]].agg(["mean", "min"]).round(3) \
        if not conf.empty else pd.DataFrame()

    ica, genes, scores = interpret.fit_modules(ds, cfg)
    interpret.top_genes(ica, genes).to_csv(tab / "ic_top_genes.csv", index=False)
    la = interpret.lineage_association(scores, ds.meta)
    la.assign(stability=ica.stability_).to_csv(tab / "ic_lineage_association.csv", index=False)
    interpret.drug_module_selection(ds, cfg, scores).to_csv(tab / "ic_selected_by_drug.csv", index=False)

    plots.fig_rho_by_model(dm, fig_dir)
    plots.fig_delta_vs_enet(dm, fig_dir)
    plots.fig_stability(ica, fig_dir)
    plots.fig_identity(pred, fig_dir)
    plots.fig_conformal(conf, fig_dir, cfg.conformal_alpha)

    cfg_dump = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(cfg).items()}
    (out / "config_used.json").write_text(json.dumps(cfg_dump, indent=2, default=list))
    with open(out / "SUMMARY.md", "w", encoding="utf-8") as f:
        f.write(f"# Results summary ({'synthetic' if a.synthetic else 'GDSC2 + DepMap'}; response {cfg.response})\n\n")
        f.write(f"Drugs ({len(drugs)}): {', '.join(drugs)}  \nRuntime: {(time.time() - t0) / 60:.1f} min\n\n")
        f.write("## Model comparison (Spearman rho, reference = elastic net)\n\n")
        f.write(md(comp) + "\n\n")
        f.write("## Leave-one-lineage-out, Spearman rho WITHIN each held-out lineage (stricter)\n\n")
        f.write(md(comp_w) + "\n\n")
        f.write("## Identity check: PCR(k) vs ICR(all k ICs)\n\n" + md(ident) + "\n\n")
        if not conf_sum.empty:
            f.write("## Split-conformal 90% intervals\n\n" + md(conf_sum, index=True) + "\n\n")
        f.write("## Modules most associated with lineage (eta^2)\n\n" +
                md(la.sort_values("eta2", ascending=False).head(10)) + "\n")
    logging.info("done in %.1f min -> %s", (time.time() - t0) / 60, out)


if __name__ == "__main__":
    main()
