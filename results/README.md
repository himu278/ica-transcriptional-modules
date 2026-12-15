# results/ — outputs

Running `python scripts/run_all.py` writes all tables to `results/tables/` and all figures to
`results/figures/`. Only these figures are stored in git:

| Figure | Shows |
|---|---|
| `figures/fig1_rho_by_model.png` | Per-drug Spearman correlation of each model (random CV and leave-one-lineage-out) |
| `figures/fig2_delta_vs_enet.png` | Difference from elastic net, per drug and model |
| `figures/fig3_ic_stability.png` | Stability of the 30 ICA modules across 20 FastICA runs |
| `figures/fig4_identity_pcr_icr.png` | Predictions of OLS on all ICs against PCR(30): identical |
| `figures/fig5_conformal_coverage.png` | Coverage of 90% conformal intervals under random CV and lineage hold-out |
