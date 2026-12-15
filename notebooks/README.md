# notebooks/ — interactive, readable walk-throughs

Jupyter notebooks for **looking at** the data and results step by step. They do not
produce the official results (that is `scripts/run_all.py`); they read them.

| Notebook | Needs first | Contents |
|---|---|---|
| `01_data_and_eda.ipynb` | `python scripts/download_data.py` | Joined data size, drug list, response distributions, lineage counts, variance spectrum of expression |
| `02_modules_and_results.ipynb` | `python scripts/run_all.py` | Model comparison tables, identity check, top genes per ICA module, lineage association, modules selected per drug, conformal coverage |

**How to open:** in VS Code open the `.ipynb` file → *Select Kernel* (top right) → choose the
Python in `.venv` → *Run All*. The notebooks expect to be run from inside `notebooks/`.
