# Data

Raw data are **not** committed (size and licences). Run

```bash
python scripts/download_data.py
```

which places three files in `data/raw/`:

| File | Source | Licence / terms |
|---|---|---|
| `GDSC2_fitted_dose_response_27Oct23.xlsx` | Genomics of Drug Sensitivity in Cancer, release 8.5 — <https://www.cancerrxgene.org/downloads/bulk_download> (direct: <https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/GDSC2_fitted_dose_response_27Oct23.xlsx>) | Free for academic use with citation; see <https://www.cancerrxgene.org/legal> |
| `OmicsExpressionProteinCodingGenesTPMLogp1.csv` | DepMap Public 24Q2 — <https://doi.org/10.6084/m9.figshare.25880521> (also <https://depmap.org/portal/data_page/>) | CC BY 4.0 |
| `Model.csv` | DepMap Public 24Q2 (same release) | CC BY 4.0 |

## Additional data for validation and interpretation

| File | Script | Source |
|---|---|---|
| `genesets/MSigDB_Hallmark_2020.gmt`, `genesets/Reactome_2022.gmt` | downloaded automatically by `scripts/run_enrichment.py` | Enrichr gene-set libraries, <https://maayanlab.cloud/Enrichr/> |

## Manual download (if the script fails)

1. GDSC2: open the bulk-download page above, section *Screening Data*, download **GDSC2 fitted dose response** (release 8.5).
2. DepMap: open the figshare record above (or the DepMap portal → Downloads → *DepMap Public 24Q2*), download the two CSV files listed.
3. Put all three files in `data/raw/` with the exact names above.

## How the files are joined

* GDSC2 `SANGER_MODEL_ID` ↔ DepMap `Model.csv` `SangerModelID` (fallback: `COSMIC_ID` ↔ `COSMICID`).
* Response: `LN_IC50` (natural log of IC50 in µM; default) or `AUC` (`--response AUC`).
* If a drug name has several `DRUG_ID`s in GDSC2, the one tested on the most cell lines is used.
* Lineage: DepMap `OncotreeLineage` (used for leave-one-lineage-out CV and the tissue-only baseline).
* Expression: log2(TPM+1); top-variance genes are selected **inside each training fold**.
* All DepMap lines with expression (including lines never screened in GDSC2) form the unlabeled pool for `ICR-external`; test lines (and, in LOLO, the whole held-out lineage) are always removed from that pool.

## Citations

* Yang W. *et al.* (2013). Genomics of Drug Sensitivity in Cancer (GDSC). *Nucleic Acids Research* 41:D955–D961.
* Iorio F. *et al.* (2016). A landscape of pharmacogenomic interactions in cancer. *Cell* 166:740–754.
* DepMap, Broad (2024). DepMap 24Q2 Public. figshare. doi:10.6084/m9.figshare.25880521.
