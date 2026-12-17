import numpy as np
import pandas as pd
import pytest

from wxd import indices, io as wio, pricing


def test_season_mask_and_wrap_labels():
    idx = pd.date_range("2020-10-01", "2021-04-30")
    m = indices.season_mask(idx, "11-01", "03-31")
    assert idx[m].min() == pd.Timestamp("2020-11-01") and idx[m].max() == pd.Timestamp("2021-03-31")
    labels = indices.season_year(idx[m], "11-01", "03-31")
    assert set(labels) == {2021}


def test_seasonal_coverage_and_degree_days(temp_series):
    cdd = indices.seasonal(indices.cdd(temp_series, 24), "05-01", "06-30", lambda g: g.sum())
    assert cdd.index.min() == 1981 and cdd.index.max() == 2020 and (cdd > 0).all()
    short = temp_series["1990-05-01":"1990-05-20"]
    assert indices.seasonal(short, "05-01", "06-30", len).isna().all()   # coverage guard


def test_simple_indices():
    s = pd.Series([0, 3, 0, 0, 0, 70, 1], index=pd.date_range("2020-06-01", periods=7), dtype=float)
    assert indices.max_dry_spell(s) == 3
    assert indices.heavy_rain_days(s) == 1
    assert indices.exceedance_days(s, 2.0) == 2
    assert indices.degree_days_above(s, 60) == 10


def test_spi_is_standard_normal(rain_series):
    monthly = rain_series.resample("MS").sum()
    s = indices.spi(monthly, scale=3).dropna()
    s = s[s.index.month.isin([8, 9, 10])]          # monsoon-accumulation months (non-degenerate)
    assert abs(s.mean()) < 0.15 and 0.8 < s.std() < 1.2


def test_cumulative_deviation_zero_mean_over_lpa(rain_series):
    dev = indices.cumulative_deviation(rain_series, "06-01", "09-30", (1991, 2020))
    assert abs(dev.loc[1991:2020].mean()) < 1e-6


def test_wide_gee_to_long():
    wide = pd.DataFrame({"ADM2_NAME": ["A", "B"], "ADM2_CODE": [1, 2],
                         "20220301_tmax_c_d20220301": [30.0, 31.0], "20220302_tmax_c_d20220302": [32.0, 33.0],
                         "0_precip_mm_d20220301": [1.0, 2.0], "Shape_Area": [5, 6]})
    long = wio.wide_gee_to_long(wide, ["ADM2_NAME", "ADM2_CODE"])
    assert set(long["band"]) == {"tmax_c", "precip_mm"}
    assert len(long) == 6
    v = long[(long.ADM2_NAME == "B") & (long.band == "tmax_c") & (long.date == pd.Timestamp("2022-03-02"))]["value"].item()
    assert v == 33.0


def test_payoffs_and_premium():
    i = np.array([90.0, 100.0, 130.0])
    assert pricing.payoff(i, "call", 100, tick=2).tolist() == [0, 0, 60]
    assert pricing.payoff(i, "put", 100).tolist() == [10, 0, 0]
    assert pricing.payoff(i, "swap", 100, cap=20).tolist() == [-10, 0, 20]
    x = np.random.default_rng(0).exponential(10, 1000)
    assert pricing.premium(x, "expected") < pricing.premium(x, "sd") < pricing.premium(x, "sd", lam=0.5)


def test_burn_detrending_removes_trend():
    years = pd.Index(range(1981, 2021))
    s = pd.Series(10 + 0.5 * (years - 1981), index=years, dtype=float)
    res = pricing.burn_analysis(s, "call", strike=25, detrend=True, to_year=2020)
    assert np.allclose(res["index"].values, s.loc[2020])                   # all years moved to 2020 level
    assert res["expected"] == pytest.approx(s.loc[2020] - 25)


def test_seasonal_ar_recovers_dynamics(temp_series):
    m = pricing.SeasonalAR(p=1, k_mean=1, k_vol=0).fit(temp_series)
    assert m.params_["phi"][0] == pytest.approx(0.7, abs=0.03)
    assert m.params_["beta"][1] * 365.25 == pytest.approx(0.03, abs=0.02)   # trend per year
    dates = pd.date_range("2021-05-01", "2021-06-30")
    paths = m.simulate(dates, n_paths=2000, burn_in=60, seed=0)
    assert paths.shape == (2000, len(dates))
    sim_cdd = pricing.make_index_fn("cdd", base_temp=24)(paths).mean()
    hist = indices.seasonal(indices.cdd(temp_series, 24), "05-01", "06-30", lambda g: g.sum())
    assert sim_cdd == pytest.approx(hist.loc[2011:2020].mean(), rel=0.1)


def test_markov_gamma_rain(rain_series):
    m = pricing.MarkovGammaRain(wet_mm=1.0).fit(rain_series)
    dates = pd.date_range("2021-06-01", "2021-09-30")
    sim = m.simulate(dates, n_paths=2000, seed=0)
    hist = indices.seasonal(rain_series, "06-01", "09-30", lambda g: g.sum())
    assert sim.sum(axis=1).mean() == pytest.approx(hist.mean(), rel=0.1)


def test_hedge_effectiveness_perfect_hedge():
    rng = np.random.default_rng(0)
    index = rng.normal(100, 10, 500)
    exposure = -3 * index                     # loses 3 per index point
    pay = pricing.payoff(index, "swap", 100, tick=3)
    he = pricing.hedge_effectiveness(exposure, pay, premium_paid=0.0)
    assert he["variance_reduction"] == pytest.approx(1.0, abs=1e-9)
    assert he["corr_exposure_payoff"] == pytest.approx(-1.0)


def test_two_timescale_model_adds_seasonal_variance():
    rng = np.random.default_rng(5)
    idx = pd.date_range("1971-01-01", "2020-12-31")
    month_anom = pd.Series(rng.normal(0, 1.5, len(idx.to_period("M").unique())), index=idx.to_period("M").unique())
    x = np.zeros(len(idx))
    for t in range(1, len(idx)):
        x[t] = 0.6 * x[t - 1] + rng.standard_normal()
    temp = pd.Series(25 + 8 * np.sin(2 * np.pi * idx.dayofyear / 365.25) + x
                     + month_anom.reindex(idx.to_period("M")).values, index=idx)
    obs_sd = indices.seasonal(temp, "03-01", "04-15", lambda g: g.mean()).std()
    d = pd.date_range("2021-03-01", "2021-04-15")
    sds = {}
    for lf in (False, True):
        m = pricing.SeasonalAR(p=2, k_mean=2, k_vol=1, monthly_lf=lf, k_trend=1).fit(temp)
        sds[lf] = m.simulate(d, 4000, burn_in=60, seed=0).mean(axis=1).std()
    assert sds[False] < obs_sd                                       # daily AR alone under-states it
    assert abs(sds[True] - obs_sd) < abs(sds[False] - obs_sd)        # two-timescale model gets closer
    assert sds[True] == pytest.approx(obs_sd, rel=0.2)
