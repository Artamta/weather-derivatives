import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def temp_series():
    """40 years of synthetic Delhi-like daily temperature: trend + seasonal mean + AR(1) noise."""
    rng = np.random.default_rng(1)
    idx = pd.date_range("1981-01-01", "2020-12-31", freq="D")
    doy = idx.dayofyear.values
    mean = 25 + 8 * np.sin(2 * np.pi * (doy - 105) / 365.25) + 0.03 * (idx.year - 1981)
    x = np.zeros(len(idx))
    for t in range(1, len(idx)):
        x[t] = 0.7 * x[t - 1] + 1.5 * rng.standard_normal()
    return pd.Series(mean + x, index=idx)


@pytest.fixture
def rain_series():
    """40 years of synthetic monsoon rainfall (wet JJAS, dry otherwise), mm/day."""
    rng = np.random.default_rng(2)
    idx = pd.date_range("1981-01-01", "2020-12-31", freq="D")
    monsoon = idx.month.isin([6, 7, 8, 9])
    p_wet = np.where(monsoon, 0.6, 0.05)
    wet = rng.random(len(idx)) < p_wet
    amt = rng.gamma(0.8, np.where(monsoon, 25, 5))
    return pd.Series(np.where(wet, amt + 1.0, 0.0), index=idx)
