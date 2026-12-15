"""Simulation study (see src/icadrug/simulation.py for the data model).# 12-14-2026

    python scripts/run_simulation.py            # full: n in {150, 400}, g in {0, .5, 1}, 10 reps
    python scripts/run_simulation.py --quick    # 2 reps, for a check
Outputs: results/simulation/tables/simulation_raw.csv, simulation_summary.csv,
         results/simulation/figures/fig6_simulation.{pdf,png}
"""
import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

from icadrug.models import MODEL_LABELS  # noqa: E402
from icadrug.simulation import run_simulation, scaling_check, summarize  # noqa: E402

SHOW = ["enet", "pcr_cv", "pc_lasso", "pls_cv", "icr_lasso", "icr_stabrel"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    warnings.simplefilter("ignore", ConvergenceWarning)
    out = ROOT / "results" / "simulation"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    sc = scaling_check(reps=1 if a.quick else 3)
    sc.to_csv(out / "tables" / "simulation_gene_scaling_check.csv")
    print(sc)
    df = run_simulation(reps=2 if a.quick else 10)
    df.to_csv(out / "tables" / "simulation_raw.csv", index=False)
    summ = summarize(df)
    summ.to_csv(out / "tables" / "simulation_summary.csv")
    print(summ)

    ns = sorted(df.n.unique())
    fig, axes = plt.subplots(1, len(ns), figsize=(5 * len(ns), 3.6), sharey=True, squeeze=False)
    for ax, n in zip(axes[0], ns):
        g = df[df.n == n].groupby(["g", "model"])["r2"].mean().unstack()
        for m in SHOW:
            if m in g:
                ls = "-" if m.startswith("icr") else "--"
                ax.plot(g.index, g[m], ls, marker="o", label=MODEL_LABELS[m])
        ax.set_title(f"n = {n} cell lines")
        ax.set_xlabel("non-Gaussianity of gene weights (g)")
        ax.grid(alpha=.3)
    axes[0][0].set_ylabel("out-of-sample $R^2$")
    axes[0][-1].legend(fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(out / "figures" / f"fig6_simulation.{ext}", bbox_inches="tight", dpi=200)
    print("saved to", out)


if __name__ == "__main__":
    main()
