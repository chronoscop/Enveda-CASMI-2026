"""Streaming scan of train.parquet scalar columns; global row_id follows parquet order.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .conditions import energy_summary
from ..utils import clean_text, to_float, write_json


TEXT_COLUMNS = ("normalized_smiles", "inchikey14", "ingest_lib", "adduct",
                "ionization_mode", "instrument_type")


def scan_metadata(train_path, cfg, out_dir):
    """Read scalar columns + CE lists only; global row_id follows parquet order."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(train_path)
    columns = list(TEXT_COLUMNS) + ["precursor_mz", "collision_energy_ev"]
    missing = set(columns) - set(pf.schema_arrow.names)
    if missing:
        raise ValueError(f"Missing train columns: {sorted(missing)}")
    codebooks = {name: {} for name in TEXT_COLUMNS}
    labels = {name: [] for name in TEXT_COLUMNS}
    chunks = []
    offset = 0
    for batch in pf.iter_batches(batch_size=int(cfg.get("metadata_batch_size", 65536)), columns=columns):
        values = batch.to_pydict()
        size = batch.num_rows
        result = {"row_id": np.arange(offset, offset + size, dtype=np.int64)}
        for name in TEXT_COLUMNS:
            book, cats = codebooks[name], labels[name]
            codes = np.empty(size, dtype=np.int32)
            for i, value in enumerate(values[name]):
                value = clean_text(value)
                code = book.get(value)
                if code is None:
                    code = len(cats)
                    cats.append(value)
                    book[value] = code
                codes[i] = code
            result[name] = codes
        result["precursor_mz"] = np.asarray([to_float(v) if to_float(v) is not None else np.nan for v in values["precursor_mz"]], dtype=np.float64)
        ce = pd.DataFrame([energy_summary(v) for v in values["collision_energy_ev"]])
        for name in ce.columns:
            dtype = bool if name in ("ce_missing", "ce_merged") else (np.int16 if name == "ce_count" else np.float32)
            result[name] = ce[name].to_numpy(dtype=dtype)
        chunks.append(pd.DataFrame(result))
        offset += size
        if len(chunks) % 10 == 0:
            print(f"Metadata: {offset:,}/{pf.metadata.num_rows:,} rows", flush=True)
    meta = pd.concat(chunks, ignore_index=True)
    for name in TEXT_COLUMNS:
        meta[name] = pd.Categorical.from_codes(meta[name].to_numpy(), labels[name])
    meta.to_parquet(out / "metadata.parquet", index=False)
    write_json(out / "metadata_manifest.json", {"rows": int(len(meta)), "path": str(train_path),
          "bytes": Path(train_path).stat().st_size, "row_id": "zero-based original parquet row position",
          "feature_exclusions": ["normalized_smiles", "inchikey14", "ingest_lib", "molecular_formula", "precursor_error_ppm"]})
    return meta
