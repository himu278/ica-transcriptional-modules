# tests/ — automatic checks that the code does what the analysis relies on

Run with `pytest -q` (about 10 seconds, simulated data only, no download needed).
GitHub Actions (`.github/workflows/tests.yml`) runs them on every push; the green
"tests passing" badge in the main README comes from here.

| Test | Guards against |
|---|---|
| `test_icr_all_equals_pcr` | The central identity: OLS on all k ICs must give the same predictions as PCR(k) (difference < 1e-6) |
| `test_ica_scores_span_pc_scores` | IC scores lie exactly in the span of the top-k PC scores |
| `test_recovers_planted_modules` | Stabilized ICA actually finds known, simulated gene modules (correlation > 0.8) and reports high stability |
| `test_splits_and_exclusion` | Leave-one-lineage-out never puts the test lineage in training; the external-ICA pool excludes test lines and the whole held-out lineage (no leakage) |
| `test_pipeline_smoke` | The full per-drug evaluation runs and returns finite predictions for every model and valid conformal coverage |

If a future change breaks one of these, `pytest` fails and shows which guarantee broke.
