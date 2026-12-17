"""Contract value as information arrives: seasonal -> S2S -> medium -> short/nowcast -> realized.

At valuation date t, the daily index path over the contract period is assembled from
  1. observed values for days <= t (realized part; ERA5-Land / IMD / IMERG),
  2. forecast ensemble members for days a forecast covers (highest-priority source wins:
     pass e.g. [nowcast, medium_range, s2s]); members are calibrated beforehand with `quantile_map`,
  3. climatology for the remaining days, by analog-year bootstrap from history (target year excluded).
     Seasonal information (SEAS5 tercile probabilities, ENSO state) enters as *weights on analog years*.

The payoff distribution follows by applying the contract's index and payoff functions to each path.
`value_trajectory` traces it through time for one season; `ladder_backtest` scores information levels
across many seasons (CRPS of the payoff, mean error, and P&L against a climatology-only pricer).
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd

from . import indices


# --------------------------------------------------------------------------- climatology by analog years
def analog_matrix(history: pd.Series, dates: pd.DatetimeIndex, exclude_years: Sequence[int] = (),
                  detrend: bool = False) -> pd.DataFrame:
    """Rows = analog years, columns = `dates`: the history values on the same calendar days.

    `dates` may span a year end; each analog row is `dates` shifted by whole years. Years with any
    missing day are dropped. With detrend=True, each row is shifted by the linear trend in the row mean
    so that all analogs sit at the target year's level (useful for warming temperatures).
    """
    target = dates[0].year
    s = history.dropna()
    first, last = s.index.min().year, s.index.max().year
    rows = {}
    for y in range(first - 1, last + 1):
        shift = y - target
        shifted = pd.DatetimeIndex([d + pd.DateOffset(years=shift) for d in dates])
        vals = s.reindex(shifted)
        if vals.isna().any() or (target + shift) in exclude_years:
            continue
        rows[target + shift] = vals.values
    A = pd.DataFrame.from_dict(rows, orient="index", columns=dates)
    if detrend and len(A) > 2:
        yrs = A.index.values.astype(float)
        slope, _ = np.polyfit(yrs, A.mean(axis=1).values, 1)
        A = A.add(slope * (target - yrs), axis=0)
    return A


def tercile_weights(season_values: pd.Series, probs: tuple[float, float, float]) -> pd.Series:
    """Analog-year weights from seasonal-forecast tercile probabilities (below, near, above normal).

    `season_values` is the per-year seasonal statistic the forecast refers to (e.g. JJAS total)."""
    v = season_values.dropna()
    lo, hi = v.quantile([1 / 3, 2 / 3])
    cat = np.where(v <= lo, 0, np.where(v <= hi, 1, 2))
    w = np.zeros(len(v))
    for c, p in enumerate(probs):
        n = (cat == c).sum()
        if n:
            w[cat == c] = p / n
    return pd.Series(w / w.sum(), index=v.index)


def kernel_weights(predictor_by_year: pd.Series, current: float, bandwidth: float) -> pd.Series:
    """Gaussian-kernel analog weights on a predictor such as ONI/RONI or DMI."""
    v = predictor_by_year.dropna()
    w = np.exp(-0.5 * ((v - current) / bandwidth) ** 2)
    return w / w.sum()


# --------------------------------------------------------------------------- path assembly
def conditional_paths(valuation_date, dates: pd.DatetimeIndex, history: pd.Series,
                      observed: pd.Series | None = None,
                      forecasts: Sequence[pd.DataFrame] | None = None,
                      analog_weights: pd.Series | None = None,
                      n: int = 5000, detrend: bool = False, seed: int | None = None):
    """Return (paths[n, len(dates)], source labels per day) given the information at `valuation_date`.

    forecasts: DataFrames indexed by target date, columns = ensemble members, issued on or before
    `valuation_date`, in priority order. Days <= valuation_date use `observed` when available.
    """
    rng = np.random.default_rng(seed)
    t = pd.Timestamp(valuation_date)
    season = int(indices.season_year(dates[-1:], f"{dates[0]:%m-%d}", f"{dates[-1]:%m-%d}")[0])
    A = analog_matrix(history, dates, exclude_years=(season, dates[0].year, dates[-1].year), detrend=detrend)
    if analog_weights is not None:
        w = analog_weights.reindex(A.index).fillna(0.0).values
        w = w / w.sum() if w.sum() > 0 else None
    else:
        w = None
    rows = rng.choice(len(A), size=n, p=w)
    paths = A.values[rows].copy()
    source = np.array(["climatology"] * len(dates), dtype=object)

    for k, fc in enumerate(reversed(list(forecasts or []))):      # lowest priority first, overwritten later
        cover = dates[(dates > t) & dates.isin(fc.index)]
        if len(cover) == 0:
            continue
        cols = np.flatnonzero(dates.isin(cover))
        F = fc.loc[cover].values                                       # days x members
        members = rng.integers(0, F.shape[1], size=n)                 # one member per path (coherent in time)
        paths[:, cols] = F[:, members].T
        source[cols] = f"forecast{len(forecasts) - 1 - k}"

    if observed is not None:
        obs = observed.reindex(dates)
        cols = np.flatnonzero((dates <= t) & obs.notna().values)
        paths[:, cols] = obs.values[cols]
        source[cols] = "observed"
    return paths, source


def payoff_distribution(paths, index_fn, payoff_fn) -> dict:
    idx = index_fn(paths)
    pay = payoff_fn(idx)
    q = np.quantile(pay, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"expected": float(pay.mean()), "sd": float(pay.std(ddof=1)), "q05": q[0], "q25": q[1],
            "q50": q[2], "q75": q[3], "q95": q[4], "prob_payout": float((pay != 0).mean()),
            "index_mean": float(idx.mean()), "_payoffs": pay}


def value_trajectory(valuation_dates, dates: pd.DatetimeIndex, history: pd.Series, index_fn, payoff_fn,
                     observed: pd.Series | None = None,
                     forecasts_at: Callable[[pd.Timestamp], Sequence[pd.DataFrame]] | None = None,
                     weights_at: Callable[[pd.Timestamp], pd.Series | None] | None = None,
                     n: int = 5000, detrend: bool = False, seed: int = 0) -> pd.DataFrame:
    """Fair-value path of one contract season as the valuation date moves towards settlement."""
    rows = []
    for t in pd.DatetimeIndex(valuation_dates):
        fcs = forecasts_at(t) if forecasts_at else None
        w = weights_at(t) if weights_at else None
        # same seed at every valuation date (common random numbers): the path changes only with information
        paths, src = conditional_paths(t, dates, history, observed, fcs, w, n, detrend, seed)
        d = payoff_distribution(paths, index_fn, payoff_fn)
        d.pop("_payoffs")
        frac = pd.Series(src).value_counts(normalize=True)
        rows.append({"valuation_date": t, **d,
                     "frac_observed": frac.get("observed", 0.0),
                     "frac_forecast": float(sum(v for k, v in frac.items() if k.startswith("forecast"))),
                     "frac_climatology": frac.get("climatology", 0.0)})
    return pd.DataFrame(rows).set_index("valuation_date")


# --------------------------------------------------------------------------- scores
def crps_ensemble(samples, obs: float) -> float:
    """CRPS of an ensemble/sample against a scalar outcome: E|X-y| - 0.5 E|X-X'| (sorted O(n log n) form)."""
    x = np.sort(np.asarray(samples, float))
    n = len(x)
    term1 = np.abs(x - obs).mean()
    term2 = (2 * np.arange(1, n + 1) - n - 1) @ x / (n * n)
    return float(max(term1 - term2, 0.0))


def skill(score, reference) -> float:
    return float(1 - np.mean(score) / np.mean(reference))


def quantile_map(values, fc_clim, obs_clim) -> np.ndarray:
    """Empirical quantile mapping: forecast value -> its CDF in the forecast climatology (same lead time)
    -> the observed climatology value at that quantile."""
    fc_sorted = np.sort(np.asarray(fc_clim, float))
    obs_sorted = np.sort(np.asarray(obs_clim, float))
    p = np.searchsorted(fc_sorted, np.asarray(values, float), side="right") / len(fc_sorted)
    return np.quantile(obs_sorted, np.clip(p, 0, 1))


# --------------------------------------------------------------------------- backtest across seasons
def ladder_backtest(seasons: Sequence[int], dates_for: Callable[[int], pd.DatetimeIndex],
                    valuation_for: Callable[[int], pd.Timestamp], history: pd.Series, index_fn, payoff_fn,
                    levels: dict[str, Callable[[int, pd.Timestamp], dict]],
                    observed: pd.Series | None = None, n: int = 5000, detrend: bool = False,
                    seed: int = 0) -> pd.DataFrame:
    """Score information levels across seasons at a fixed valuation lead.

    levels: name -> f(season, valuation_date) returning kwargs for `conditional_paths`
            (`forecasts`, `analog_weights`). Include a level returning {} as the climatology baseline.
    Returns one row per (season, level): expected payoff, realized payoff, CRPS, error.
    """
    observed = history if observed is None else observed
    out = []
    for s in seasons:
        dates = dates_for(s)
        realized_path = observed.reindex(dates)
        if realized_path.isna().any():
            continue
        realized = float(payoff_fn(index_fn(realized_path.values[None, :]))[0])
        t = valuation_for(s)
        for name, make in levels.items():
            kw = make(s, t) or {}
            # common random numbers across levels: identical information -> identical price
            paths, _ = conditional_paths(t, dates, history, observed, kw.get("forecasts"),
                                         kw.get("analog_weights"), n, detrend, seed + s)
            d = payoff_distribution(paths, index_fn, payoff_fn)
            out.append({"season": s, "level": name, "valuation_date": t, "expected": d["expected"],
                        "sd": d["sd"], "realized": realized, "error": d["expected"] - realized,
                        "crps": crps_ensemble(d["_payoffs"], realized)})
    return pd.DataFrame(out)


def ladder_summary(bt: pd.DataFrame, reference: str = "climatology", margin: float = 0.0) -> pd.DataFrame:
    """Per level: mean CRPS, CRPS skill vs reference, RMSE, and the P&L of trading against a pricer that
    uses only `reference` (buy when own value > reference price + margin, sell when below)."""
    ref = bt[bt.level == reference].set_index("season")
    rows = []
    for name, g in bt.groupby("level", sort=False):
        g = g.set_index("season")
        g = g.loc[ref.index.intersection(g.index)]
        r = ref.loc[g.index]
        edge = g["expected"] - r["expected"]
        pos = np.sign(edge) * (edge.abs() > margin)
        pnl = pos * (g["realized"] - r["expected"])
        rows.append({"level": name, "n": len(g), "crps": g["crps"].mean(),
                     "crps_skill": skill(g["crps"], r["crps"]),
                     "rmse": float(np.sqrt((g["error"] ** 2).mean())),
                     "pnl_vs_reference_mean": float(pnl.mean()), "pnl_hit_rate": float((pnl > 0)[pos != 0].mean())
                     if (pos != 0).any() else np.nan})
    return pd.DataFrame(rows).set_index("level")
