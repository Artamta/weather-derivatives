"""Weather indices for derivative contracts and hazard measurement.

All functions take pandas Series indexed by daily DatetimeIndex (temperatures in deg C, precipitation
in mm/day) unless noted. Seasons are given as "MM-DD" strings and may wrap the year end
(e.g. "11-01" -> "03-31"); a wrapped season is labelled by the year in which it ends.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

IMD_RAINY_DAY_MM = 2.5      # IMD rainy-day threshold
IMD_HEAVY_RAIN_MM = 64.5    # IMD "heavy rain" threshold


# --------------------------------------------------------------------------- seasons
def _md(s: str) -> tuple[int, int]:
    m, d = s.split("-")
    return int(m), int(d)


def season_mask(index: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    key = index.month * 100 + index.day
    (sm, sd), (em, ed) = _md(start), _md(end)
    lo, hi = sm * 100 + sd, em * 100 + ed
    return (key >= lo) & (key <= hi) if lo <= hi else (key >= lo) | (key <= hi)


def season_year(index: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    """Season label: calendar year, or the end year for seasons that wrap the year end."""
    (sm, sd), (em, ed) = _md(start), _md(end)
    if sm * 100 + sd <= em * 100 + ed:
        return index.year.values
    return np.where(index.month * 100 + index.day >= sm * 100 + sd, index.year + 1, index.year)


def seasonal(series: pd.Series, start: str, end: str, func: Callable[[pd.Series], float],
             min_coverage: float = 0.95) -> pd.Series:
    """Apply `func` to each season's daily values; seasons with < min_coverage of days present -> NaN."""
    s = series.dropna()
    m = season_mask(s.index, start, end)
    s = s[m]
    labels = season_year(s.index, start, end)
    full = pd.date_range("2001-01-01", "2001-12-31")            # non-leap reference year
    expected = int(season_mask(full, start, end).sum())
    out = s.groupby(labels).apply(lambda g: func(g) if len(g) >= min_coverage * expected else np.nan)
    out.index.name = "season"
    return out


# --------------------------------------------------------------------------- daily indices
def cdd(tmean: pd.Series, base: float = 24.0) -> pd.Series:
    return (tmean - base).clip(lower=0)


def hdd(tmean: pd.Series, base: float = 18.0) -> pd.Series:
    return (base - tmean).clip(lower=0)


def exceedance_days(x: pd.Series, threshold: float, above: bool = True) -> float:
    x = x.dropna()
    return float((x > threshold).sum() if above else (x < threshold).sum())


def degree_days_above(x: pd.Series, threshold: float) -> float:
    return float((x.dropna() - threshold).clip(lower=0).sum())


def max_run(flags: pd.Series | np.ndarray) -> int:
    """Longest run of True values."""
    a = np.asarray(flags, dtype=bool)
    if not a.any():
        return 0
    padded = np.concatenate([[0], a.astype(int), [0]])
    d = np.diff(padded)
    return int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max())


def max_dry_spell(precip: pd.Series, wet_mm: float = IMD_RAINY_DAY_MM) -> int:
    return max_run(precip.dropna() < wet_mm)


def heavy_rain_days(precip: pd.Series, threshold: float = IMD_HEAVY_RAIN_MM) -> float:
    return exceedance_days(precip, threshold)


# --------------------------------------------------------------------------- rainfall deviation
def long_period_average(precip: pd.Series, start: str, end: str, years: tuple[int, int]) -> float:
    totals = seasonal(precip, start, end, lambda g: g.sum())
    return float(totals.loc[years[0]:years[1]].mean())


def cumulative_deviation(precip: pd.Series, start: str, end: str, lpa_years: tuple[int, int],
                         percent: bool = False) -> pd.Series:
    """Seasonal total minus the long-period average (mm, or % of LPA)."""
    totals = seasonal(precip, start, end, lambda g: g.sum())
    lpa = totals.loc[lpa_years[0]:lpa_years[1]].mean()
    dev = totals - lpa
    return 100 * dev / lpa if percent else dev


def cumulative_to_date(precip: pd.Series, start: str, end: str) -> pd.Series:
    """Running season-to-date total, reset at each season start (for monthly-expiry settlement)."""
    s = precip[season_mask(precip.index, start, end)]
    return s.groupby(season_year(s.index, start, end)).cumsum()


# --------------------------------------------------------------------------- SPI
def spi(precip_monthly: pd.Series, scale: int = 3, ref: tuple[int, int] | None = None) -> pd.Series:
    """Standardized Precipitation Index on monthly totals (McKee et al. 1993).

    Gamma distribution per calendar month fitted to the `scale`-month rolling totals over the reference
    years, with a point mass at zero. Returns a monthly Series of SPI values.
    """
    acc = precip_monthly.rolling(scale, min_periods=scale).sum()
    out = pd.Series(np.nan, index=acc.index)
    for month in range(1, 13):
        sel = acc[acc.index.month == month].dropna()
        fit = sel if ref is None else sel[(sel.index.year >= ref[0]) & (sel.index.year <= ref[1])]
        if len(fit) < 10:
            continue
        q = (fit <= 0).mean()
        pos = fit[fit > 0]
        a, _, b = stats.gamma.fit(pos, floc=0)
        cdf = q + (1 - q) * stats.gamma.cdf(sel.clip(lower=0), a, loc=0, scale=b)
        out.loc[sel.index] = stats.norm.ppf(np.clip(cdf, 1e-6, 1 - 1e-6))
    return out


# --------------------------------------------------------------------------- anomalies & aggregation
def daily_climatology(x: pd.Series, years: tuple[int, int] | None = None, window: int = 31) -> pd.DataFrame:
    """Day-of-year mean and std with circular smoothing (Feb-29 mapped onto day 59)."""
    s = x.dropna()
    if years:
        s = s[(s.index.year >= years[0]) & (s.index.year <= years[1])]
    doy = _doy365(s.index)
    g = s.groupby(doy)
    clim = pd.DataFrame({"mean": g.mean(), "std": g.std()}).reindex(range(1, 366))
    pad = window // 2
    wrapped = pd.concat([clim.iloc[-pad:], clim, clim.iloc[:pad]])
    smooth = wrapped.rolling(window, center=True, min_periods=1).mean().iloc[pad:-pad]
    smooth.index = range(1, 366)
    return smooth


def _doy365(index: pd.DatetimeIndex) -> np.ndarray:
    doy = index.dayofyear.values.copy()
    leap = index.is_leap_year
    doy[leap & (doy > 59)] -= 1
    return doy


def standardized_anomaly(x: pd.Series, years: tuple[int, int] | None = None, window: int = 31) -> pd.Series:
    clim = daily_climatology(x, years, window)
    doy = _doy365(x.index)
    return (x - clim["mean"].values[doy - 1]) / clim["std"].values[doy - 1]


def weighted_mean(df: pd.DataFrame, value: str, weight: str, by: list[str]) -> pd.Series:
    """Weight-averaged `value` within groups, ignoring missing values (weights renormalised)."""
    d = df[by + [value, weight]].dropna(subset=[value])
    num = (d[value] * d[weight]).groupby([d[b] for b in by]).sum()
    den = d[weight].groupby([d[b] for b in by]).sum()
    return num / den
