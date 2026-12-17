"""Hazard -> price econometrics.

* seasonal_abnormal_path: event-study path of log prices against the same calendar window in other
  years (mandi/retail prices are strongly seasonal, so the baseline must be seasonal).
* market_model_car: abnormal returns for traded futures around policy/weather dates.
* local_projections: Jorda (2005) impulse responses of log prices to weather shocks, single series or
  panel (commodity x state) with entity and month-of-year fixed effects.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- event studies
def _daily_log(price: pd.Series, fill_limit: int = 7) -> pd.Series:
    s = np.log(price[price > 0]).sort_index()
    s = s[~s.index.duplicated()]
    return s.asfreq("D").interpolate(limit=fill_limit, limit_area="inside")


def seasonal_abnormal_path(price: pd.Series, event_date, pre: int = -30, post: int = 90,
                           baseline_years: Sequence[int] | None = None, exclude: Sequence[int] = ()) -> pd.DataFrame:
    """Log-price change relative to `event_date` versus the mean change over the same calendar window
    in baseline years. Returns per day offset: actual, baseline mean/sd, abnormal, z."""
    s = _daily_log(price)
    ev = pd.Timestamp(event_date)
    offsets = np.arange(pre, post + 1)

    def path(anchor):
        idx = anchor + pd.to_timedelta(offsets, unit="D")
        v = s.reindex(idx).values
        base = s.get(anchor, np.nan)
        return v - base

    actual = path(ev)
    years = baseline_years or sorted(set(s.dropna().index.year))
    base_paths = []
    for y in years:
        if y == ev.year or y in exclude:
            continue
        try:
            anchor = ev.replace(year=y)
        except ValueError:                       # 29 Feb
            anchor = ev.replace(year=y, day=28)
        p = path(anchor)
        if np.isfinite(p).mean() > 0.9:
            base_paths.append(p)
    B = np.array(base_paths) if base_paths else np.full((1, len(offsets)), np.nan)
    mean, sd = np.nanmean(B, axis=0), np.nanstd(B, axis=0, ddof=1) if len(B) > 1 else np.nan
    out = pd.DataFrame({"actual": actual, "baseline_mean": mean, "baseline_sd": sd}, index=offsets)
    out["abnormal"] = out["actual"] - out["baseline_mean"]
    out["z"] = out["abnormal"] / out["baseline_sd"]
    out.index.name = "day"
    out.attrs["n_baseline_years"] = len(base_paths)
    return out


def market_model_car(returns: pd.Series, market: pd.Series | None, event_date,
                     est: tuple[int, int] = (-250, -30), win: tuple[int, int] = (-5, 20)) -> pd.DataFrame:
    """Abnormal returns in trading-day event time. market=None -> constant-mean model."""
    r = returns.dropna().sort_index()
    pos = r.index.searchsorted(pd.Timestamp(event_date))
    lo, hi = pos + est[0], pos + est[1]
    if lo < 0 or pos + win[1] >= len(r):
        raise ValueError("not enough data around the event")
    est_r = r.iloc[lo:hi]
    ev_r = r.iloc[pos + win[0]: pos + win[1] + 1]
    if market is not None:
        m = market.reindex(r.index)
        X = np.column_stack([np.ones(len(est_r)), m.iloc[lo:hi].values])
        ok = np.isfinite(X).all(1)
        beta, *_ = np.linalg.lstsq(X[ok], est_r.values[ok], rcond=None)
        resid = est_r.values[ok] - X[ok] @ beta
        expected = beta[0] + beta[1] * m.iloc[pos + win[0]: pos + win[1] + 1].values
    else:
        resid = est_r.values - est_r.mean()
        expected = np.full(len(ev_r), est_r.mean())
    sigma = resid.std(ddof=2 if market is not None else 1)
    ar = ev_r.values - expected
    out = pd.DataFrame({"date": ev_r.index, "ar": ar, "car": np.nancumsum(ar)},
                       index=pd.RangeIndex(win[0], win[0] + len(ar), name="day"))
    out["t_car"] = out["car"] / (sigma * np.sqrt(np.arange(1, len(ar) + 1)))
    return out


# --------------------------------------------------------------------------- local projections
def local_projections(df: pd.DataFrame, y: str, shock: str, horizons: Sequence[int] = range(0, 13),
                      time: str = "date", entity: str | None = None, controls: Sequence[str] = (),
                      lags: int = 2, month_fe: bool = True, cov: str = "auto", level: float = 0.90) -> pd.DataFrame:
    """Impulse response of `y` (already in logs) to `shock` at each horizon h:

        y_{i,t+h} - y_{i,t-1} = beta_h * shock_{i,t} + sum_l (gamma_l dy_{i,t-l} + delta_l shock_{i,t-l})
                                + controls + entity FE + month-of-year FE + e

    cov: 'hac' (Newey-West, lags h+1; default for a single series), 'entity' (cluster by entity; default
    for panels), or 'twoway' (entity and time).
    """
    import statsmodels.api as sm
    from scipy import stats

    d = df.reset_index(drop=time in df.columns)          # time may be a column, the index, or both
    d = d.sort_values(([entity] if entity else []) + [time]).reset_index(drop=True)
    g = d.groupby(entity) if entity else d
    d["_dy"] = g[y].diff()
    for l in range(1, lags + 1):
        d[f"_dy_l{l}"] = (d.groupby(entity) if entity else d)["_dy"].shift(l)
        d[f"_shock_l{l}"] = (d.groupby(entity) if entity else d)[shock].shift(l)
    d["_y_lag1"] = (d.groupby(entity) if entity else d)[y].shift(1)
    if cov == "auto":
        cov = "entity" if entity else "hac"
    zcrit = stats.norm.ppf(0.5 + level / 2)

    rows = []
    for h in horizons:
        lead = (d.groupby(entity) if entity else d)[y].shift(-h)
        dep = lead - d["_y_lag1"]
        X = d[[shock] + [f"_dy_l{l}" for l in range(1, lags + 1)] +
              [f"_shock_l{l}" for l in range(1, lags + 1)] + list(controls)].copy()
        if month_fe:
            X = X.join(pd.get_dummies(pd.to_datetime(d[time]).dt.month, prefix="m", drop_first=True, dtype=float))
        if entity:
            X = X.join(pd.get_dummies(d[entity], prefix="e", drop_first=True, dtype=float))
        X = sm.add_constant(X.astype(float))
        ok = dep.notna() & X.notna().all(1)
        if ok.sum() < X.shape[1] + 5:
            continue
        model = sm.OLS(dep[ok].values, X[ok])
        if cov == "hac":
            res = model.fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
        elif cov == "entity":
            res = model.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.loc[ok, entity])[0]})
        elif cov == "twoway":
            groups = np.column_stack([pd.factorize(d.loc[ok, entity])[0], pd.factorize(d.loc[ok, time])[0]])
            res = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
        else:
            raise ValueError(cov)
        b, se = res.params[shock], res.bse[shock]
        rows.append({"h": h, "beta": b, "se": se, "lo": b - zcrit * se, "hi": b + zcrit * se, "n": int(ok.sum())})
    return pd.DataFrame(rows).set_index("h")


def to_monthly_log_price(price: pd.Series, how: str = "mean") -> pd.Series:
    """Daily/irregular price -> monthly log price (month start index)."""
    p = price[price > 0]
    return np.log(getattr(p.resample("MS"), how)())
