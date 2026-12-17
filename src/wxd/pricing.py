"""Weather-derivative pricing.

* Payoffs for calls / puts / swaps on a weather index, with optional cap.
* Burn analysis on (optionally detrended) historical index values (Jewson & Brix 2005).
* SeasonalAR: daily temperature = trend + Fourier seasonal mean + AR(p) residual with Fourier seasonal
  volatility. AR(1) is the discrete Alaton-Djehiche-Stillberger (2002) OU model; AR(p) is the discrete
  analogue of the Benth-Saltyte Benth-Koekebakker (2007) CAR(p) model.
* MarkovGammaRain: first-order wet/dry Markov chain with monthly gamma amounts.
* Premium principles and hedge effectiveness.

Index functions operate on 2-D arrays (n_paths, n_days) so that the same definition is used for
historical burn, model Monte Carlo and the forecast-horizon module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

IndexFn = Callable[[np.ndarray], np.ndarray]


# --------------------------------------------------------------------------- index definitions
def make_index_fn(kind: str, **p) -> IndexFn:
    """Return f(paths[n, days]) -> index[n]. Kinds mirror config/contracts.yaml `index`."""
    if kind == "cdd":
        base = p.get("base_temp", 24.0)
        return lambda x: np.clip(x - base, 0, None).sum(axis=-1)
    if kind == "hdd":
        base = p.get("base_temp", 18.0)
        return lambda x: np.clip(base - x, 0, None).sum(axis=-1)
    if kind == "exceedance_days":
        thr = p["threshold"]
        return lambda x: (x > thr).sum(axis=-1).astype(float)
    if kind == "degree_days_above":
        thr = p["threshold"]
        return lambda x: np.clip(x - thr, 0, None).sum(axis=-1)
    if kind == "total":
        return lambda x: x.sum(axis=-1)
    if kind == "cumulative_deviation_from_lpa":
        lpa = p["lpa"]
        return lambda x: x.sum(axis=-1) - lpa
    raise ValueError(f"unknown index kind {kind!r}")


# --------------------------------------------------------------------------- payoffs & premiums
def payoff(index, kind: str, strike: float, tick: float = 1.0, cap: float | None = None) -> np.ndarray:
    i = np.asarray(index, dtype=float)
    if kind == "call":
        out = np.clip(i - strike, 0, None)
    elif kind == "put":
        out = np.clip(strike - i, 0, None)
    elif kind == "swap":
        out = i - strike
    else:
        raise ValueError(f"unknown instrument {kind!r}")
    out = tick * out
    if cap is not None:
        out = np.clip(out, -cap, cap)
    return out


def strike_from(spec, values) -> float:
    """Absolute strike, or 'pXX' -> XX-th percentile of `values`."""
    if isinstance(spec, str) and spec.startswith("p"):
        return float(np.nanpercentile(np.asarray(values, float), float(spec[1:])))
    return float(spec)


def premium(payoffs, principle: str = "sd", lam: float = 0.2, alpha: float = 0.95,
            rate: float = 0.0, tenor_years: float = 0.0) -> float:
    """Expected payoff + risk loading, discounted: 'expected', 'sd' (E+lam*sd), 'var' (E+lam*var),
    'quantile' (E + lam*(q_alpha - E))."""
    x = np.asarray(payoffs, float)
    x = x[~np.isnan(x)]
    e = x.mean()
    load = {"expected": 0.0,
            "sd": lam * x.std(ddof=1),
            "var": lam * x.var(ddof=1),
            "quantile": lam * (np.quantile(x, alpha) - e)}[principle]
    return float(np.exp(-rate * tenor_years) * (e + load))


# --------------------------------------------------------------------------- burn analysis
def detrend_linear(index_by_year: pd.Series, to_year: int | None = None) -> pd.Series:
    """Shift each year's index along an OLS linear trend to the level of `to_year` (default: last year)."""
    s = index_by_year.dropna()
    yrs = s.index.astype(float)
    slope, intercept = np.polyfit(yrs, s.values, 1)
    target = float(to_year if to_year is not None else yrs.max())
    return s + slope * (target - yrs)


def burn_analysis(index_by_year: pd.Series, kind: str, strike, tick: float = 1.0,
                  cap: float | None = None, detrend: bool = True, to_year: int | None = None,
                  years: tuple[int, int] | None = None, **premium_kw) -> dict:
    s = index_by_year.dropna()
    if years:
        s = s.loc[years[0]:years[1]]
    adj = detrend_linear(s, to_year) if detrend else s
    k = strike_from(strike, adj)
    pay = pd.Series(payoff(adj.values, kind, k, tick, cap), index=adj.index)
    n = len(pay)
    return {
        "strike": k,
        "index": adj,
        "payoffs": pay,
        "expected": float(pay.mean()),
        "sd": float(pay.std(ddof=1)),
        "se_expected": float(pay.std(ddof=1) / np.sqrt(n)),
        "prob_payout": float((pay != 0).mean()),
        "premium": premium(pay.values, **premium_kw),
        "n_years": n,
    }


# --------------------------------------------------------------------------- temperature model
def _fourier(doy: np.ndarray, k: int) -> np.ndarray:
    w = 2 * np.pi * doy / 365.25
    cols = [f(j * w) for j in range(1, k + 1) for f in (np.sin, np.cos)]
    return np.column_stack(cols) if cols else np.empty((len(doy), 0))


@dataclass
class SeasonalAR:
    """T_t = a + b*t + Fourier_K(doy) + L_m(t) + X_t,  X_t = sum phi_i X_{t-i} + sigma(doy) z_t.

    monthly_lf=True adds a slow component L_m: the monthly-mean residual follows an AR(1) across months
    with calendar-month innovation s.d. A pure daily AR(p) forgets anomalies within days and so
    under-states interannual variance of seasonal indices (and the tail of threshold-count contracts);
    the monthly component restores persistent "hot month" regimes.
    """
    p: int = 3
    k_mean: int = 3
    k_vol: int = 2
    bootstrap_z: bool = True
    monthly_lf: bool = False
    k_trend: int = 0          # harmonics in a seasonally varying trend (t x Fourier): spring may warm faster
    params_: dict = field(default_factory=dict, repr=False)

    def _mean_design(self, idx: pd.DatetimeIndex) -> np.ndarray:
        t = (idx - self.params_["t0"]).days.values.astype(float)
        doy = idx.dayofyear.values
        cols = [np.ones(len(idx)), t, _fourier(doy, self.k_mean)]
        if self.k_trend:
            cols.append(t[:, None] * _fourier(doy, self.k_trend) / 3652.5)
        return np.column_stack(cols)

    def fit(self, temp: pd.Series) -> "SeasonalAR":
        s = temp.asfreq("D").interpolate(limit=3).dropna()
        self.params_["t0"] = s.index[0]
        X = self._mean_design(s.index)
        beta, *_ = np.linalg.lstsq(X, s.values, rcond=None)
        resid = s.values - X @ beta
        resid_full = resid.copy()
        if self.monthly_lf:
            r = pd.Series(resid, index=s.index)
            per = r.index.to_period("M")
            mm = r.groupby(per).mean()
            rho = float(mm.autocorr(1))
            eta = pd.Series(mm.values[1:] - rho * mm.values[:-1], index=mm.index[1:])
            lf_sd = eta.groupby(eta.index.month).std()
            self.params_.update(lf_rho=rho, lf_sd=lf_sd.reindex(range(1, 13)).fillna(lf_sd.mean()).values)
            resid = resid - r.groupby(per).transform("mean").values
        # AR(p) on (high-frequency) residuals
        Y = resid[self.p:]
        L = np.column_stack([resid[self.p - i:-i] for i in range(1, self.p + 1)])
        phi, *_ = np.linalg.lstsq(L, Y, rcond=None)
        eps = Y - L @ phi
        # seasonal volatility on squared innovations
        doy = s.index.dayofyear.values[self.p:]
        V = np.column_stack([np.ones(len(doy)), _fourier(doy, self.k_vol)])
        gamma, *_ = np.linalg.lstsq(V, eps ** 2, rcond=None)
        sig2 = np.clip(V @ gamma, 1e-4, None)
        z = eps / np.sqrt(sig2)
        if self.monthly_lf:
            # monthly means of the residual also contain averaged daily noise; remove that share
            # (long-run variance of the daily AR / days per month) so it is not counted twice
            lrv = sig2.mean() / max(1 - phi.sum(), 1e-3) ** 2
            var_mm = float(mm.var())
            shrink = np.sqrt(max(1 - (lrv / 30.4) / var_mm, 0.05))
            self.params_["lf_sd"] = self.params_["lf_sd"] * shrink
            self.params_["lf_shrink"] = float(shrink)
        self.params_.update(beta=beta, phi=phi, gamma=gamma, z=z, last_resid=resid[-self.p:][::-1].copy(),
                            last_date=s.index[-1], resid=pd.Series(resid_full, index=s.index))
        return self

    def mean(self, idx: pd.DatetimeIndex) -> np.ndarray:
        return self._mean_design(idx) @ self.params_["beta"]

    def sigma(self, idx: pd.DatetimeIndex) -> np.ndarray:
        V = np.column_stack([np.ones(len(idx)), _fourier(idx.dayofyear.values, self.k_vol)])
        return np.sqrt(np.clip(V @ self.params_["gamma"], 1e-4, None))

    def simulate(self, dates: pd.DatetimeIndex, n_paths: int = 10_000, init_resid: np.ndarray | None = None,
                 burn_in: int = 0, seed: int | None = None) -> np.ndarray:
        """Simulate daily temperatures on `dates` (n_paths x len(dates)).

        init_resid: most-recent-first residuals [X_{t-1}, ..., X_{t-p}] at dates[0]-1; zeros = unconditional
        (use burn_in > 0 to draw from the stationary distribution instead).
        """
        rng = np.random.default_rng(seed)
        phi = self.params_["phi"]
        full = pd.date_range(dates[0] - pd.Timedelta(days=burn_in), dates[-1]) if burn_in else dates
        mu, sig = self.mean(full), self.sigma(full)
        if self.bootstrap_z:
            z = rng.choice(self.params_["z"], size=(n_paths, len(full)))
        else:
            z = rng.standard_normal((n_paths, len(full)))
        state = np.zeros((n_paths, self.p)) if init_resid is None else np.tile(init_resid, (n_paths, 1))
        out = np.empty((n_paths, len(full)))
        for j in range(len(full)):
            x = state @ phi + sig[j] * z[:, j]
            out[:, j] = mu[j] + x
            state = np.column_stack([x, state[:, :-1]])
        if self.monthly_lf:
            out += self._simulate_lf(full, n_paths, rng)
        return out[:, burn_in:] if burn_in else out

    def _simulate_lf(self, full: pd.DatetimeIndex, n_paths: int, rng) -> np.ndarray:
        """Monthly AR(1) slow component, started from its stationary distribution, mapped to days."""
        rho, sd = self.params_["lf_rho"], self.params_["lf_sd"]
        months = full.to_period("M")
        uniq = months.unique()
        lf = rng.standard_normal(n_paths) * sd.mean() / np.sqrt(max(1 - rho ** 2, 1e-6))
        vals = np.empty((n_paths, len(uniq)))
        for j, m in enumerate(uniq):
            lf = rho * lf + sd[m.month - 1] * rng.standard_normal(n_paths)
            vals[:, j] = lf
        return vals[:, uniq.get_indexer(months)]


# --------------------------------------------------------------------------- rainfall model
@dataclass
class MarkovGammaRain:
    """Wet/dry first-order Markov occurrence + gamma amounts, parameters by calendar month."""
    wet_mm: float = 1.0
    params_: dict = field(default_factory=dict, repr=False)

    def fit(self, precip: pd.Series) -> "MarkovGammaRain":
        s = precip.dropna()
        wet = s >= self.wet_mm
        prev = wet.shift(1)
        for m in range(1, 13):
            sel = (s.index.month == m) & prev.notna().values
            w, pw = wet[sel], prev[sel].astype(bool)
            p01 = w[~pw].mean() if (~pw).any() else 0.0
            p11 = w[pw].mean() if pw.any() else 0.0
            amounts = s[sel & wet.values] - self.wet_mm
            amounts = amounts[amounts > 0]
            if len(amounts) >= 10:
                a, _, b = stats.gamma.fit(amounts, floc=0)
            else:
                a, b = 1.0, max(amounts.mean(), 1.0) if len(amounts) else 1.0
            self.params_[m] = (float(np.nan_to_num(p01)), float(np.nan_to_num(p11)), a, b)
        return self

    def simulate(self, dates: pd.DatetimeIndex, n_paths: int = 10_000, init_wet: bool | np.ndarray = False,
                 seed: int | None = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        wet = np.broadcast_to(np.asarray(init_wet, bool), (n_paths,)).copy()
        out = np.zeros((n_paths, len(dates)))
        for j, d in enumerate(dates):
            p01, p11, a, b = self.params_[d.month]
            wet = rng.random(n_paths) < np.where(wet, p11, p01)
            out[wet, j] = self.wet_mm + rng.gamma(a, b, wet.sum())
        return out


# --------------------------------------------------------------------------- Monte Carlo pricing
def mc_price(paths: np.ndarray, index_fn: IndexFn, kind: str, strike, tick: float = 1.0,
             cap: float | None = None, **premium_kw) -> dict:
    idx = index_fn(paths)
    k = strike_from(strike, idx)
    pay = payoff(idx, kind, k, tick, cap)
    return {"strike": k, "index": idx, "payoffs": pay, "expected": float(pay.mean()),
            "sd": float(pay.std(ddof=1)), "se_expected": float(pay.std(ddof=1) / np.sqrt(len(pay))),
            "prob_payout": float((pay != 0).mean()), "premium": premium(pay, **premium_kw)}


# --------------------------------------------------------------------------- hedging
def hedge_effectiveness(exposure, payoffs, premium_paid: float, alpha: float = 0.05) -> dict:
    """Compare an exposure (e.g. revenue, yield, -cost; higher = better) with and without the hedge.

    Returns variance reduction, std, and lower-tail CVaR at `alpha` for both, and the correlation
    between exposure and payoff (negative = the hedge pays when exposure is bad).
    """
    e = np.asarray(exposure, float)
    pay = np.asarray(payoffs, float)
    ok = ~(np.isnan(e) | np.isnan(pay))
    e, pay = e[ok], pay[ok]
    h = e + pay - premium_paid

    def cvar(x):
        q = np.quantile(x, alpha)
        return float(x[x <= q].mean())

    return {
        "n": int(ok.sum()),
        "corr_exposure_payoff": float(np.corrcoef(e, pay)[0, 1]) if pay.std() > 0 else np.nan,
        "std_unhedged": float(e.std(ddof=1)),
        "std_hedged": float(h.std(ddof=1)),
        "variance_reduction": float(1 - h.var(ddof=1) / e.var(ddof=1)),
        "cvar_unhedged": cvar(e),
        "cvar_hedged": cvar(h),
    }
