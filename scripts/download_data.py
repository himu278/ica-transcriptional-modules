"""Download the three public input files into data/raw/.

    python scripts/download_data.py

Files
-----
1. GDSC2 fitted dose response, release 8.5 (Sanger, Genomics of Drug Sensitivity in Cancer)
2. DepMap Public 24Q2  OmicsExpressionProteinCodingGenesTPMLogp1.csv  (CC BY 4.0, figshare)
3. DepMap Public 24Q2  Model.csv                                        (CC BY 4.0, figshare)

The DepMap files are located through the figshare API (article 25880521 = "DepMap 24Q2 Public").
If any download fails, download the file manually (see data/README.md) and place it in data/raw/.
"""
import json
import shutil
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
GDSC_URL = ("https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/"
            "GDSC2_fitted_dose_response_27Oct23.xlsx")
FIGSHARE_ARTICLE = 25880521
DEPMAP_FILES = ["OmicsExpressionProteinCodingGenesTPMLogp1.csv", "Model.csv"]
UA = {"User-Agent": "Mozilla/5.0 (ica-drug-response downloader)"}


def fetch(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.name} already present")
        return
    print(f"[get ] {url}\n    -> {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA)) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(dest)


def figshare_files(article_id):
    url = f"https://api.figshare.com/v2/articles/{article_id}/files?page_size=1000"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA)) as r:
        return {f["name"]: f["download_url"] for f in json.load(r)}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    ok = True
    try:
        fetch(GDSC_URL, RAW / GDSC_URL.rsplit("/", 1)[1])
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"[FAIL] GDSC2: {e}")
    try:
        files = figshare_files(FIGSHARE_ARTICLE)
        for name in DEPMAP_FILES:
            if name not in files:
                ok = False
                print(f"[FAIL] {name} not listed in figshare article {FIGSHARE_ARTICLE}")
                continue
            fetch(files[name], RAW / name)
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"[FAIL] DepMap via figshare: {e}")
    if not ok:
        sys.exit("Some files failed - see data/README.md for manual download links.")
    print("All input files are in", RAW)


if __name__ == "__main__":
    main()
