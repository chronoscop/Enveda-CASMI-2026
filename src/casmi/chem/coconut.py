"""COCONUT natural-product structure snapshot (CC0): download and SMILES extraction.
"""
from pathlib import Path
import urllib.request
import zipfile

import pandas as pd

from ..utils import file_sha256


COCONUT_URL = "https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_csv_lite-10-2026.zip"


# ----------------------------------------------------------------------------- COCONUT
def fetch_coconut(source, out_dir, url=COCONUT_URL):
    """Attached zip/csv (file or folder) if given, else download the official snapshot."""
    if source:
        path = Path(source)
        if path.is_dir():
            files = sorted(list(path.rglob("*.zip")) + list(path.rglob("*.csv")), key=lambda p: -p.stat().st_size)
            if not files:
                raise FileNotFoundError(f"No COCONUT zip/csv under {path}")
            path = files[0]
        return path
    target = Path(out_dir) / url.rsplit("/", 1)[-1]
    if not target.is_file():
        print("Downloading COCONUT:", url, flush=True)
        temporary = target.with_suffix(".part")
        urllib.request.urlretrieve(url, temporary)
        temporary.replace(target)
    return target


def read_coconut_smiles(path):
    """One row per distinct SMILES string; prefers a column named canonical_smiles."""
    path = Path(path)
    if path.suffix == ".zip":
        archive = zipfile.ZipFile(path)
        member = max((m for m in archive.infolist() if m.filename.lower().endswith(".csv")), key=lambda m: m.file_size)
        opener = lambda: archive.open(member)
    else:
        opener = lambda: open(path, "rb")
    with opener() as handle:
        first = handle.readline().decode("utf-8", errors="replace")
    sep = max([",", "\t", ";"], key=first.count)
    with opener() as handle:
        header = pd.read_csv(handle, nrows=0, sep=sep).columns.tolist()
    lower = {c.lower(): c for c in header}
    smiles_col = lower.get("canonical_smiles") or next((c for c in header if "smiles" in c.lower()), None)
    if smiles_col is None:
        raise ValueError(f"No SMILES column in COCONUT file; columns: {header[:30]}")
    id_col = lower.get("identifier") or lower.get("coconut_id")
    use = [smiles_col] + ([id_col] if id_col else [])
    with opener() as handle:
        frame = pd.read_csv(handle, usecols=use, dtype=str, sep=sep)
    frame = frame.rename(columns={smiles_col: "smiles", **({id_col: "coconut_id"} if id_col else {})})
    frame = frame.dropna(subset=["smiles"])
    frame["smiles"] = frame.smiles.str.strip()
    frame = frame[frame.smiles.ne("")].drop_duplicates("smiles").reset_index(drop=True)
    return frame, {"file": str(path), "file_sha256": file_sha256(path), "smiles_column": smiles_col,
                   "separator": sep, "columns": header, "distinct_smiles": len(frame)}
