# %% [markdown]
# # 07 · The forecast-horizon ladder: contract value as information arrives
#
# At valuation date *t*, the payoff distribution of a contract over [T1, T2] combines
# realized weather (days ≤ t) + forecast members (days a forecast covers) + analog-year climatology (the rest);
# seasonal information (ENSO) re-weights the analog years. See `wxd/horizon.py`.
#
# **Part A (runs now, ERA5-Land points + NOAA RONI):**
# 1. Value trajectories through the 2022 wheat heatwave and the 2024 Delhi heatwave.
# 2. *Potential* value of each horizon: replace the days a medium-range (15 d) or S2S (46 d) forecast would
#    cover by what actually happened ("oracle"), and score CRPS skill vs climatology across 1991–2026 at several leads.
#    This is the upper bound any real forecast can reach.
#
# **Part B (Colab, cloud Zarr):** the *realized* value: ECMWF IFS ENS (medium range), ECMWF extended-range
# reforecasts (S2S) and SEAS5 terciles replace the oracles. Realized / potential = share of the bound captured.

# %%
import os, sys
if "google.colab" in sys.modules:
    from google.colab import drive; drive.mount("/content/drive")
    os.environ["WXD_ROOT"] = "/content/drive/MyDrive/weather-derivatives"
sys.path.insert(0, os.path.join(os.environ.get("WXD_ROOT", os.path.abspath("..")), "src"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from wxd import config, horizon, indices, io as wio, plotstyle as ps, pricing
ps.use()
pts = wio.load("points_era5land_daily", "weather")
series = lambda point, var: pts[pts.point == point].set_index("date")[var].asfreq("D")
roni = wio.load("climate_indices_monthly", "indices")["roni"].dropna()
C = config.contracts()

# %% [markdown]
# ## Contracts as (series, period, index, payoff)

# %%
wheat_pts = [p for p in config.regions()["points"] if p.startswith("wheat_")]
belt_tmax = pd.concat({p: series(p, "tmax_c") for p in wheat_pts}, axis=1).mean(axis=1).dropna()
delhi_tmean = series("delhi_safdarjung", "tmean_c").dropna()

def heat_days(s):
    return indices.seasonal(s, "03-01", "04-15", lambda g: indices.exceedance_days(g, 35.0))

def season_cdd(s):
    return indices.seasonal(indices.cdd(s, 24.0), "05-01", "06-30", lambda g: g.sum())

CONTRACTS = {
    "wheat_heat_call": dict(series=belt_tmax, start="03-01", end="04-15",
                            index_fn=pricing.make_index_fn("exceedance_days", threshold=35.0),
                            strike=pricing.detrend_linear(heat_days(belt_tmax).loc[1981:2026], 2027).quantile(0.7),
                            detrend=True),
    "delhi_cdd": dict(series=delhi_tmean, start="05-01", end="06-30",
                      index_fn=pricing.make_index_fn("cdd", base_temp=24.0),
                      strike=pricing.detrend_linear(season_cdd(delhi_tmean).loc[1981:2026], 2027).median(),
                      detrend=True),
}
for k, c in CONTRACTS.items():
    c["payoff_fn"] = (lambda K: (lambda i: pricing.payoff(i, "call", K)))(c["strike"])
    c["dates_for"] = (lambda c: (lambda y: pd.date_range(f"{y}-{c['start']}", f"{y}-{c['end']}")))(c)
    print(k, "strike", round(c["strike"], 1))

def enso_weights_at(t, bandwidth=0.5):
    """Analog-year weights from the latest RONI known at t (1-month publication lag) vs the same month in past years."""
    t = pd.Timestamp(t)
    m = (t - pd.DateOffset(months=1)).to_period("M").to_timestamp()
    if m not in roni.index:
        return None
    same_month = roni[roni.index.month == m.month]
    by_year = pd.Series(same_month.values, index=same_month.index.year)
    # analog year y uses the ENSO state in the same calendar month of year y (season label alignment)
    return horizon.kernel_weights(by_year.drop(m.year, errors="ignore"), roni.loc[m], bandwidth)

# %% [markdown]
# ## 1 · Value trajectories through two heatwaves

# %%
cases = [("wheat_heat_call", 2022, pd.date_range("2021-12-01", "2022-04-16", freq="5D")),
         ("delhi_cdd", 2024, pd.date_range("2024-02-01", "2024-07-01", freq="5D"))]
traj = {}
for name, year, vdates in cases:
    c = CONTRACTS[name]
    d = c["dates_for"](year)
    traj[name] = horizon.value_trajectory(vdates, d, c["series"], c["index_fn"], c["payoff_fn"],
                                          observed=c["series"], weights_at=enso_weights_at, n=4000,
                                          detrend=c["detrend"])
    traj[name]["realized"] = float(c["payoff_fn"](c["index_fn"](c["series"].reindex(d).values[None, :]))[0])
    wio.save(traj[name].reset_index(), f"trajectory_{name}_{year}", "results")
traj["wheat_heat_call"][["expected", "q05", "q95", "frac_observed", "realized"]].iloc[::4].round(2)

# %%
import matplotlib.dates as mdates
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, (name, year, _) in zip(axes, cases):
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    t = traj[name]
    ax.fill_between(t.index, t["q05"], t["q95"], color=ps.BLUE_RAMP[1], lw=0)
    ax.plot(t.index, t["expected"], color=ps.SERIES[0])
    ax.axhline(t["realized"].iloc[0], color=ps.SERIES[1], lw=1.5, ls="--")
    T1 = CONTRACTS[name]["dates_for"](year)[0]
    ax.axvline(T1, color=ps.INK_2, lw=0.8, ls=":")
    ps.direct_label(ax, t.index[0], t["realized"].iloc[0], f"realized payoff {t['realized'].iloc[0]:.0f}", dx=0, dy=8)
    ps.direct_label(ax, T1, ax.get_ylim()[1] * 0.92, "period starts", dx=4)
    ax.set_title({"wheat_heat_call": "Wheat heat call, 2022 (days Tmax>35 °C above strike)",
                  "delhi_cdd": "Delhi CDD call, 2024 (CDD above strike)"}[name], fontsize=10)
    ax.set_ylabel("Payoff (index points)")
fig.suptitle("Fair value (line) and 5–95% range (band) as the valuation date moves: climatology + ENSO → realized",
             x=0.01, ha="left", fontsize=11, fontweight="semibold", color=ps.INK)
fig.tight_layout()
ps.save(fig, "07_value_trajectories")

# %% [markdown]
# ## 2 · Potential value of each forecast horizon (oracle bounds), 1991–2026

# %%
def oracle(days_ahead):
    """Perfect forecast covering days (t, t + days_ahead]: an upper bound for a real forecast with that range."""
    def make(contract):
        def level(season, t):
            d = contract["dates_for"](season)
            cover = d[(d > t) & (d <= t + pd.Timedelta(days=days_ahead))]
            if len(cover) == 0:
                return {}
            return {"forecasts": [pd.DataFrame({0: contract["series"].reindex(cover).values}, index=cover)]}
        return level
    return make

LEADS = [60, 30, 15, 7, 0, -15, -30]            # days before the period starts (negative = inside the period;
                                                # realized days to date are then known at every level)
rows = []
for name, c in CONTRACTS.items():
    for lead in LEADS:
        levels = {"climatology": lambda s, t: {},
                  "ENSO-weighted": lambda s, t: {"analog_weights": enso_weights_at(t)},
                  "oracle medium-range (15 d)": oracle(15)(c),
                  "oracle S2S (46 d)": oracle(46)(c)}
        bt = horizon.ladder_backtest(range(1991, 2027), c["dates_for"],
                                     (lambda c, lead: (lambda y: c["dates_for"](y)[0] - pd.Timedelta(days=lead + 1)))(c, lead),
                                     c["series"], c["index_fn"], c["payoff_fn"], levels, n=2000, detrend=c["detrend"])
        summ = horizon.ladder_summary(bt)
        summ["contract"], summ["lead_days"] = name, lead
        rows.append(summ.reset_index())
potential = pd.concat(rows, ignore_index=True)
wio.save(potential, "potential_value_ladder", "results")
potential.pivot_table(index=["contract", "lead_days"], columns="level", values="crps_skill").round(2)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
order = ["ENSO-weighted", "oracle medium-range (15 d)", "oracle S2S (46 d)"]
for ax, name in zip(axes, CONTRACTS):
    p = potential[potential.contract == name].pivot(index="lead_days", columns="level", values="crps_skill")
    for lvl, color in zip(order, ps.SERIES):
        ax.plot(p.index, p[lvl], color=color, marker="o", ms=5, label=lvl)
    ax.axhline(0, color=ps.INK_2, lw=0.8)
    ax.invert_xaxis()
    ax.axvline(0, color=ps.INK_2, lw=0.8, ls=":")
    ax.set(xlabel="Days before period start (negative = inside the period)", title=name.replace("_", " "))
axes[0].set_ylabel("CRPS skill vs climatology")
axes[0].legend(loc="upper left")
fig.suptitle("How much better can each horizon price the contract? (upper bounds, 1991–2026)", x=0.01, ha="left",
             fontsize=11, fontweight="semibold", color=ps.INK)
fig.tight_layout()
ps.save(fig, "07_potential_value_ladder")

# %% [markdown]
# ## Part B · Realized value with real forecasts (Colab)
#
# 1. Open stores (`wxd.cloudzarr.STORES`), check variable names/units with `describe`.
# 2. For each init date, box-mean daily Tmax (wheat_nw box) or Tmean (delhi_ncr box) per member → `daily_forecast_table`.
# 3. Quantile-map each lead day's members to the contract series (`horizon.quantile_map`, fitted on other years).
# 4. Re-run the ladder with `forecasts=[medium_range, s2s]` levels and compare with the oracle bounds above.

# %%
RUN_CLOUD = "google.colab" in sys.modules
if RUN_CLOUD:
    from wxd import cloudzarr
    box = config.regions()["forecast_boxes"]["wheat_nw"]
    ens = cloudzarr.open_store("ifs_ens_15d")
    print(cloudzarr.describe(ens))
    VAR = "temperature_2m"                       # check the describe() output; dynamical uses CF-style names
    inits = pd.date_range("2021-02-01", "2026-04-15", freq="D")
    inits = inits[(inits.month.isin([2, 3, 4]))]
    tab = cloudzarr.daily_forecast_table(ens[VAR], box, inits, how="max", offset=-273.15 if ens[VAR].attrs.get("units") == "K" else 0.0)
    wio.save(tab, "ifs_ens_wheat_nw_tmax", "forecasts")
    # S2S reforecasts: same pattern with STORES["planette_s2s_reforecast"] (2006-2025, 10 members, 1.5 deg)
