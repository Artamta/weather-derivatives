"""Price and climate-index fetchers (no API keys) plus loaders for CEDA (Ashoka) Indian price exports.

Everything is parsed in memory and returned as tidy DataFrames; save with `wxd.io.save`.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config

UA = {"User-Agent": "Mozilla/5.0 (wxd research; +https://github.com)"}
SEASON_CENTER_MONTH = {"DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
                       "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12}


def _get(url: str, timeout: int = 120) -> bytes:
    r = requests.get(url, headers=UA, timeout=timeout)
    r.raise_for_status()
    return r.content


# --------------------------------------------------------------------------- global futures
def yf_close(tickers: dict[str, str] | None = None, start: str = "2000-01-01", end: str | None = None) -> pd.DataFrame:
    """Daily close of continuous front-month futures (columns = config names)."""
    import yfinance as yf

    tickers = tickers or config.commodities()["global_futures"]
    raw = yf.download(list(tickers.values()), start=start, end=end, auto_adjust=False, progress=False)
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    for t in [t for t in tickers.values() if t not in close or close[t].isna().all()]:   # retry failures
        retry = yf.download(t, start=start, end=end, auto_adjust=False, progress=False)
        if len(retry):
            col = retry["Close"]
            close[t] = col.iloc[:, 0] if isinstance(col, pd.DataFrame) else col
    inv = {v: k for k, v in tickers.items()}
    close = close.rename(columns=inv)
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.index.name = "date"
    return close.dropna(how="all")


def roll_jumps(close: pd.Series, threshold: float = 0.06) -> pd.Series:
    """Days with |log return| above threshold - inspect these for front-month roll artefacts."""
    r = np.log(close).diff()
    return r[r.abs() > threshold]


# --------------------------------------------------------------------------- World Bank / FAO / IMF
def pink_sheet(url: str | None = None, series: dict[str, str] | None = None) -> pd.DataFrame:
    """World Bank CMO 'Monthly Prices' (nominal USD). Columns renamed via config `pink_sheet.series`
    (exact stripped match first, then substring); series=None keeps every column."""
    cfg = config.commodities()["pink_sheet"]
    raw = pd.read_excel(io.BytesIO(_get(url or cfg["url_xlsx"])), sheet_name="Monthly Prices", header=None)
    start = raw.index[raw[0].astype(str).str.match(r"^\d{4}M\d{2}$")][0]
    names = [str(c).strip() for c in raw.iloc[start - 2]]
    units = [str(c).strip() for c in raw.iloc[start - 1]]
    df = raw.iloc[start:].copy()
    df.columns = names
    df.index = pd.to_datetime(df.iloc[:, 0].str.replace("M", "-"), format="%Y-%m")
    df.index.name = "date"
    df = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    df.attrs["units"] = dict(zip(names[1:], units[1:]))
    series = cfg["series"] if series is None and cfg.get("series") else series
    if not series:
        return df
    out = {}
    lower = {c.lower(): c for c in df.columns}
    for key, label in series.items():
        lab = label.strip().lower()
        col = lower.get(lab) or next((c for lc, c in lower.items() if lab in lc), None)
        if col is not None:
            out[key] = df[col]
    return pd.DataFrame(out)


def fao_ffpi(url: str | None = None) -> pd.DataFrame:
    """FAO Food Price Index and sub-indices, monthly (2014-2016 = 100)."""
    text = _get(url or config.commodities()["fao_ffpi_csv"]).decode("utf-8", "replace")
    lines = text.splitlines()
    h = next(i for i, l in enumerate(lines) if l.lower().startswith("date,"))
    df = pd.read_csv(io.StringIO("\n".join(lines[h:])))
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")].dropna(how="all")
    df = df[df["Date"].astype(str).str.match(r"^\d{4}-\d{2}$")]
    df.index = pd.to_datetime(df.pop("Date"), format="%Y-%m")
    df.index.name = "date"
    df.columns = [re.sub(r"\W+", "_", c.strip().lower()).strip("_") for c in df.columns]
    return df.apply(pd.to_numeric, errors="coerce")


# --------------------------------------------------------------------------- climate indices
def oni(url: str | None = None, relative: bool = True) -> pd.Series:
    """Monthly ENSO index (3-month running mean anomaly placed on its centre month).
    relative=True -> NOAA Relative ONI (official since Feb 2026)."""
    key = "roni" if relative else "oni"
    text = _get(url or config.commodities()["climate_indices"][key]).decode()
    df = pd.read_csv(io.StringIO(text), sep=r"\s+")
    df["month"] = df["SEAS"].map(SEASON_CENTER_MONTH)
    idx = pd.to_datetime(dict(year=df["YR"], month=df["month"], day=1))
    return pd.Series(df["ANOM"].values, index=idx, name=key).sort_index()


def dmi(url: str | None = None) -> pd.Series:
    """Indian Ocean Dipole Mode Index (HadISST), monthly; PSL 'year + 12 values' layout."""
    text = _get(url or config.commodities()["climate_indices"]["dmi"]).decode()
    lines = text.splitlines()
    y0, y1 = map(int, lines[0].split()[:2])
    recs = []
    for l in lines[1:]:
        parts = l.split()
        if len(parts) == 13 and parts[0].isdigit() and y0 <= int(parts[0]) <= y1:
            for m, v in enumerate(map(float, parts[1:]), start=1):
                recs.append((pd.Timestamp(int(parts[0]), m, 1), np.nan if v <= -99 else v))
    return pd.Series(dict(recs), name="dmi").sort_index()


def omi(url: str | None = None) -> pd.DataFrame:
    """MJO OLR index (daily PC1, PC2, amplitude) + RMM-style phase 1-8."""
    text = _get(url or config.commodities()["climate_indices"]["omi"]).decode()
    df = pd.read_csv(io.StringIO(text), sep=r"\s+", header=None,
                     names=["year", "month", "day", "pc1", "pc2", "amplitude"])
    df.index = pd.to_datetime(df[["year", "month", "day"]])
    df.index.name = "date"
    # OMI (PC2, -PC1) corresponds to RMM (RMM1, RMM2); phase from the angle in that plane
    ang = np.degrees(np.arctan2(-df["pc1"], df["pc2"])) % 360
    df["phase"] = ((ang + 180) // 45 % 8 + 1).astype(int)
    return df[["pc1", "pc2", "amplitude", "phase"]]


# --------------------------------------------------------------------------- WFP (HDX) India retail prices
WFP_INDIA_CSV = ("https://data.humdata.org/dataset/dc663585-4b6f-46ae-a6d6-b2f3e4ea32b5/resource/"
                 "3b1ff071-6b01-4998-aa62-2f3efb5d4888/download/wfp_food_prices_ind.csv")


def wfp_india(url: str | None = None, commodities: list[str] | None = None, pricetype: str = "Retail") -> pd.DataFrame:
    """WFP/HDX India food prices (monthly, ~170 markets, DCA source, no key): tidy market-level table."""
    df = pd.read_csv(io.BytesIO(_get(url or WFP_INDIA_CSV, timeout=300)), low_memory=False)
    df = df[~df["date"].astype(str).str.startswith("#")]
    df["date"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.start_time
    df = df[df["pricetype"] == pricetype]
    if commodities:
        df = df[df["commodity"].isin(commodities)]
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    keep = ["date", "admin1", "market", "latitude", "longitude", "commodity", "unit", "price"]
    return df[keep].dropna(subset=["price"]).reset_index(drop=True)


def chain_index(df: pd.DataFrame, value: str = "price", by: str = "commodity", unit: str = "market",
                level_period: tuple[str, str] = ("2018-01-01", "2019-12-31"), trim: float = 0.1,
                min_markets: int = 3, max_gap: int = 6, level_stat: str = "median") -> pd.DataFrame:
    """National series robust to markets entering/leaving.

    Each month's step = trimmed mean (not median: retail prices are sticky, so the median change is often
    exactly 0) of each market's log change since its last observation (bridging gaps up to `max_gap` months,
    so a month missing everywhere does not lose the change across it). Steps are cumulated and scaled to the
    cross-market median level in `level_period`. Months with < `min_markets` observations are NaN.
    """
    from scipy.stats import trim_mean

    out = []
    for com, g in df.groupby(by):
        w = g.pivot_table(index="date", columns=unit, values=value, aggfunc="mean").sort_index()
        w = w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="MS"))
        lw = np.log(w)
        dlog = (lw - lw.ffill(limit=max_gap).shift(1)).clip(-1.5, 1.5)   # change since last observation
        n = dlog.notna().sum(axis=1)
        step = dlog.apply(lambda r: trim_mean(r.dropna(), trim) if r.notna().sum() >= min_markets else np.nan,
                          axis=1)
        lvl = np.exp(step.fillna(0.0).cumsum())
        lvl[((w.notna().sum(axis=1) < min_markets) | (n < min_markets)).values] = np.nan
        ref = getattr(w.loc[level_period[0]:level_period[1]], level_stat)(axis=1).mean()
        scale = ref / lvl.loc[level_period[0]:level_period[1]].mean()
        out.append(pd.DataFrame({"date": lvl.index, by: com, value: lvl.values * scale,
                                 "n_markets": w.notna().sum(axis=1).values, "n_changes": n.values}))
    return pd.concat(out, ignore_index=True)


def wfp_national(market_df: pd.DataFrame, zone_switch: str = "2023-08-01") -> pd.DataFrame:
    """National monthly retail series from WFP India: city chain index (mean-level) until the month before
    `zone_switch`; from then on WFP publishes only five zonal averages, whose plain mean is used.
    Column `source` marks the regime so plots can show the break."""
    cities = market_df[~market_df["market"].str.endswith("Zone") & (market_df["date"] < zone_switch)]
    zones = market_df[market_df["market"].str.endswith("Zone") & (market_df["date"] >= zone_switch)]
    a = chain_index(cities, level_stat="mean").assign(source="cities")
    b = (zones.groupby(["date", "commodity"])["price"].agg(["mean", "size"]).reset_index()
         .rename(columns={"mean": "price", "size": "n_markets"}).assign(source="5 zones"))
    return pd.concat([a, b], ignore_index=True).sort_values(["commodity", "date"]).reset_index(drop=True)


# --------------------------------------------------------------------------- electricity demand
GRID_INDIA_CSV = "https://robbieandrew.github.io/india/data/POSOCO_data.csv"
GRID_COLS = {"NR: DemandMet": "nr_peak_mw", "NR: EnergyMet": "nr_energy_gwh", "NR: MaximumDemand": "nr_max_mw",
             "India: DemandMet": "india_peak_mw", "India: EnergyMet": "india_energy_gwh",
             "India: MaximumDemand": "india_max_mw"}


def grid_india_daily(url: str | None = None) -> pd.DataFrame:
    """Daily electricity demand from Grid-India (POSOCO) reports, parsed by Robbie Andrew (2013->).
    Peak demand met (MW, evening peak), energy met (GWh/day), maximum demand (MW); Northern region + all-India."""
    df = pd.read_csv(io.BytesIO(_get(url or GRID_INDIA_CSV, timeout=300)), low_memory=False)
    df.index = pd.to_datetime(df.pop("yyyymmdd").astype(int).astype(str), format="%Y%m%d")
    df.index.name = "date"
    return df[list(GRID_COLS)].rename(columns=GRID_COLS).apply(pd.to_numeric, errors="coerce").dropna(how="all")


# --------------------------------------------------------------------------- CEDA (Ashoka) loaders
_ALIASES = {
    "date": ["date", "arrival_date", "price_date", "reported_date", "t"],
    "state": ["state", "state_name"],
    "district": ["district", "district_name"],
    "market": ["market", "market_name", "mandi", "centre", "center"],
    "commodity": ["commodity", "commodity_name", "item"],
    "variety": ["variety"],
    "min_price": ["min_price", "minimum_price", "min_price_rs_quintal"],
    "max_price": ["max_price", "maximum_price", "max_price_rs_quintal"],
    "modal_price": ["modal_price", "modal_price_rs_quintal", "modal"],
    "price": ["price", "retail_price", "wholesale_price", "value"],
    "arrivals": ["arrivals", "arrival", "arrivals_tonnes", "quantity"],
}


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    clean = {c: re.sub(r"[^a-z0-9]+", "_", str(c).lower()).strip("_") for c in df.columns}
    df = df.rename(columns=clean)
    rename = {}
    for std, opts in _ALIASES.items():
        hit = next((c for c in df.columns if c in opts), None)
        if hit and std not in df.columns:
            rename[hit] = std
    df = df.rename(columns=rename)
    if "date" in df:
        df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
    for c in ("min_price", "max_price", "modal_price", "price", "arrivals"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_ceda(paths: str | Path | list, commodities: list[str] | None = None) -> pd.DataFrame:
    """Load one or more CSV exports from agmarknet.ceda.ashoka.edu.in / dca.ceda.ashoka.edu.in,
    normalise column names, and optionally filter commodities (case-insensitive)."""
    paths = [paths] if isinstance(paths, (str, Path)) else paths
    df = pd.concat([normalise_columns(pd.read_csv(p, low_memory=False)) for p in paths], ignore_index=True)
    if commodities and "commodity" in df:
        df = df[df["commodity"].str.lower().isin([c.lower() for c in commodities])]
    return df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


def national_series(df: pd.DataFrame, value: str = "modal_price", weight: str | None = "arrivals",
                    freq: str = "D") -> pd.DataFrame:
    """Collapse market-level prices to one series per commodity (arrival-weighted median-robust mean)."""
    d = df.dropna(subset=[value]).copy()
    lo, hi = d.groupby("commodity")[value].transform(lambda s: s.quantile(0.01)), \
        d.groupby("commodity")[value].transform(lambda s: s.quantile(0.99))
    d = d[(d[value] >= lo) & (d[value] <= hi)]
    d["period"] = d["date"].dt.to_period(freq).dt.start_time
    if weight and weight in d and d[weight].notna().any():
        d["_w"] = d[weight].fillna(0).clip(lower=0) + 1e-9
        g = d.groupby(["commodity", "period"])
        out = (g.apply(lambda x: np.average(x[value], weights=x["_w"]))).rename(value).reset_index()
    else:
        out = d.groupby(["commodity", "period"])[value].median().reset_index()
    return out.rename(columns={"period": "date"})
