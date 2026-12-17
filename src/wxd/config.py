"""Project paths and YAML config loading.

Locally the project root is inferred from this file. On Colab, keep the project folder on Google Drive
and set WXD_ROOT=/content/drive/MyDrive/weather-derivatives (and optionally WXD_DATA).
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("WXD_ROOT", Path(__file__).resolve().parents[2]))
CONFIG_DIR = ROOT / "config"
DATA_DIR = Path(os.environ.get("WXD_DATA", ROOT / "data"))
PROCESSED = DATA_DIR / "processed"
FIGURES = ROOT / "figures"


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    """Load `config/<name>.yaml` (name without extension)."""
    with open(CONFIG_DIR / f"{name}.yaml") as f:
        return yaml.safe_load(f)


def regions() -> dict:
    return load("regions")


def commodities() -> dict:
    return load("commodities")


def contracts() -> dict:
    return load("contracts")


def events():
    """Event catalogue as a DataFrame (one row per event, dates parsed)."""
    import pandas as pd

    df = pd.DataFrame(load("events")["events"])
    for col in ("start", "end"):
        if col in df:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    df["verify"] = df.get("verify", False).fillna(False).astype(bool)
    return df


def gaul_name(state: str) -> str:
    """Map a project state name to its FAO GAUL 2015 spelling."""
    return regions().get("gaul_aliases", {}).get(state, state)
