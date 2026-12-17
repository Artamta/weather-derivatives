import numpy as np
import pandas as pd
import pytest

from wxd import econ, horizon, pricing

CDD = pricing.make_index_fn("cdd", base_temp=24)


def call_at(k):
    return lambda i: pricing.payoff(i, "call", k)


def test_crps_and_quantile_map():
    assert horizon.crps_ensemble([3.0] * 10, 5.0) == pytest.approx(2.0)
    x = np.random.default_rng(0).normal(size=20000)
    assert horizon.crps_ensemble(x, 0.0) == pytest.approx(0.2337, abs=0.01)   # N(0,1) at y=0
    clim = np.random.default_rng(1).normal(10, 2, 5000)
    assert np.allclose(horizon.quantile_map([8, 10, 12], clim, clim), [8, 10, 12], atol=0.15)
    shifted = horizon.quantile_map([12.0], clim + 2, clim)
    assert shifted[0] == pytest.approx(10.0, abs=0.15)


def test_tercile_and_kernel_weights():
    v = pd.Series(np.arange(30, dtype=float), index=range(1991, 2021))
    w = horizon.tercile_weights(v, (0.6, 0.3, 0.1))
    assert w.sum() == pytest.approx(1.0)
    assert w.loc[1991:2000].sum() == pytest.approx(0.6)
    k = horizon.kernel_weights(v, 5.0, 2.0)
    assert k.idxmax() == 1996


def test_paths_information_sets(temp_series):
    dates = pd.date_range("2015-05-01", "2015-06-30")
    truth = temp_series.reindex(dates)
    realized = CDD(truth.values[None, :])[0]
    # after settlement: fully observed -> degenerate at realized
    p, src = horizon.conditional_paths("2015-07-01", dates, temp_series, observed=temp_series, n=200, seed=0)
    assert set(src) == {"observed"} and np.allclose(CDD(p), realized)
    # climatology only: target year excluded from analogs
    p, src = horizon.conditional_paths("2015-04-01", dates, temp_series, n=4000, seed=0)
    assert set(src) == {"climatology"} and CDD(p).std() > 0
    # perfect single-member forecast covering the whole period -> degenerate at realized
    fc = pd.DataFrame({0: truth.values}, index=dates)
    p, src = horizon.conditional_paths("2015-04-30", dates, temp_series, observed=temp_series,
                                       forecasts=[fc], n=200, seed=0)
    assert set(src) == {"forecast0"} and np.allclose(CDD(p), realized)


def test_value_trajectory_converges(temp_series):
    dates = pd.date_range("2015-05-01", "2015-06-30")
    realized = CDD(temp_series.reindex(dates).values[None, :])[0]
    vt = horizon.value_trajectory(pd.date_range("2015-04-01", "2015-07-01", freq="15D"), dates, temp_series,
                                  CDD, lambda i: i, observed=temp_series, n=2000)
    assert vt["frac_observed"].iloc[-1] == 1.0
    assert vt["expected"].iloc[-1] == pytest.approx(realized)
    assert vt["sd"].iloc[0] > vt["sd"].iloc[-2] > vt["sd"].iloc[-1]


def test_ladder_perfect_forecast_has_skill(temp_series):
    seasons = range(2005, 2021)
    dates_for = lambda s: pd.date_range(f"{s}-05-01", f"{s}-06-30")
    valuation_for = lambda s: pd.Timestamp(f"{s}-04-30")

    def perfect(s, t):
        d = dates_for(s)
        return {"forecasts": [pd.DataFrame({0: temp_series.reindex(d).values}, index=d)]}

    bt = horizon.ladder_backtest(seasons, dates_for, valuation_for, temp_series, CDD, lambda i: i,
                                 levels={"climatology": lambda s, t: {}, "perfect": perfect}, n=1000)
    summ = horizon.ladder_summary(bt)
    assert summ.loc["perfect", "crps_skill"] == pytest.approx(1.0)
    assert summ.loc["climatology", "crps_skill"] == pytest.approx(0.0)


def test_seasonal_abnormal_path_detects_jump():
    idx = pd.date_range("2010-01-01", "2020-12-31")
    base = 2000 * np.exp(0.3 * np.sin(2 * np.pi * idx.dayofyear / 365.25))
    price = pd.Series(base, index=idx)
    price["2019-10-15":] *= np.exp(0.4)                           # +40 log-points shock
    out = econ.seasonal_abnormal_path(price, "2019-10-10", pre=-10, post=30, exclude=[2020])
    assert out.loc[-10:4, "abnormal"].abs().max() < 1e-3   # leap-year day shifts only
    assert out.loc[10:30, "abnormal"].mean() == pytest.approx(0.4, abs=1e-2)


def test_local_projections_recover_irf():
    rng = np.random.default_rng(0)
    n = 600
    shock = rng.standard_normal(n)
    true = np.array([0.5, 0.8, 1.0, 0.6, 0.3, 0.0])                # cumulative response at h
    dy = np.zeros(n)
    impulse = np.diff(np.concatenate([[0], true]))
    for t in range(n):
        for h, b in enumerate(impulse):
            if t - h >= 0:
                dy[t] += b * shock[t - h]
    dy += 0.2 * rng.standard_normal(n)
    df = pd.DataFrame({"date": pd.date_range("1970-01-01", periods=n, freq="MS"), "y": np.cumsum(dy), "s": shock})
    irf = econ.local_projections(df, "y", "s", horizons=range(6), lags=0, month_fe=False)
    assert np.allclose(irf["beta"].values, true, atol=0.08)


def test_market_model_car():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2021-01-01", "2023-01-01")
    m = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
    r = 0.8 * m + rng.normal(0, 0.005, len(idx))
    ev = pd.Timestamp("2022-05-13")
    r.iloc[r.index.searchsorted(ev)] += 0.05
    out = econ.market_model_car(r, m, ev)
    assert out.loc[0, "ar"] == pytest.approx(0.05, abs=0.015)
    assert out.loc[0, "t_car"] > 3
