"""Parquet helpers and the local storage guard.

Policy: the laptop only ever holds aggregated tables under data/processed (target < 1 GB).
Gridded NetCDF/GRIB/Zarr is processed in GEE or Colab and never written here.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import pandas as pd

from . import config

RAW_SUFFIXES = {".nc", ".nc4", ".grib", ".grib2", ".grb", ".grb2", ".zarr", ".h5", ".hdf", ".tif", ".tiff"}
BUDGET_BYTES = 1_000_000_000


def save(df: pd.DataFrame, name: str, subdir: str = "") -> Path:
    """Write `df` to data/processed/<subdir>/<name>.parquet (zstd, float64 -> float32)."""
    out = config.PROCESSED / subdir / f"{name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    for c in df.select_dtypes("float64").columns:
        df[c] = df[c].astype("float32")
    df.to_parquet(out, compression="zstd", index=isinstance(df.index, pd.DatetimeIndex))
    return out


def load(name: str, subdir: str = "") -> pd.DataFrame:
    return pd.read_parquet(config.PROCESSED / subdir / f"{name}.parquet")


def storage_report(path: Path | None = None, budget: int = BUDGET_BYTES) -> dict:
    """Size of the data folder, any raw gridded files that slipped in, and free disk space."""
    path = Path(path or config.DATA_DIR)
    files = [p for p in path.rglob("*") if p.is_file()] if path.exists() else []
    total = sum(p.stat().st_size for p in files)
    raw = [str(p) for p in files if p.suffix.lower() in RAW_SUFFIXES]
    free = shutil.disk_usage(path if path.exists() else config.ROOT).free
    return {
        "data_bytes": total,
        "data_gb": round(total / 1e9, 3),
        "within_budget": total <= budget,
        "raw_gridded_files": raw,
        "disk_free_gb": round(free / 1e9, 2),
    }


_DATE_TOKEN = re.compile(r"^d?(\d{8})$")


def wide_gee_to_long(df: pd.DataFrame, id_cols: list[str]) -> pd.DataFrame:
    """Reshape a GEE `toBands()` + `reduceRegions` export into long format.

    Columns look like '20220301_temperature_2m_max' (ERA5-Land system:index prefix) or
    '0_precip_d20220301' (custom daily images). Returns id_cols + ['date', 'band', 'value'].
    """
    value_cols = [c for c in df.columns if c not in id_cols and c not in ("system:index", ".geo")]
    rows = []
    for c in value_cols:
        tokens = c.split("_")
        date = next((m.group(1) for t in tokens if (m := _DATE_TOKEN.match(t))), None)
        if date is None:
            continue
        band_tokens = [t for t in tokens if not _DATE_TOKEN.match(t)]
        if band_tokens and band_tokens[0].isdigit():      # toBands index prefix on custom collections
            band_tokens = band_tokens[1:]
        rows.append((c, pd.Timestamp(date), "_".join(band_tokens)))
    meta = pd.DataFrame(rows, columns=["col", "date", "band"])
    long = df[id_cols + list(meta["col"])].melt(id_vars=id_cols, var_name="col", value_name="value")
    long = long.merge(meta, on="col").drop(columns="col")
    return long[id_cols + ["date", "band", "value"]].sort_values(id_cols + ["band", "date"]).reset_index(drop=True)
