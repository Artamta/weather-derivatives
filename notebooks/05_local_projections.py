# %% [markdown]
# # 05 · Local projections: impulse responses of prices to weather/climate shocks
#
# **Part A (runs now):** ENSO surprises → world food prices (World Bank, monthly). Shock = innovation in NOAA
# Relative ONI (residual of RONI on its own two lags), so the response is to *news* about ENSO, not its level.
#
# **Part B (needs GEE + CEDA data):** state-level weather shocks (monsoon rainfall anomaly, heat-day anomaly)
# → mandi prices, commodity × state panel with state and month fixed effects, clustered by state.

# %%
import os, sys
if "google.colab" in sys.modules:
    from google.colab import drive; drive.mount("/content/drive")
    os.environ["WXD_ROOT"] = "/content/drive/MyDrive/weather-derivatives"
sys.path.insert(0, os.path.join(os.environ.get("WXD_ROOT", os.path.abspath("..")), "src"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import statsmodels.api as sm
from wxd import config, econ, indices, io as wio, plotstyle as ps
ps.use()

# %%
clim = wio.load("climate_indices_monthly", "indices")
pink = wio.load("pink_sheet_monthly", "prices")
roni = clim["roni"].dropna()
X = sm.add_constant(pd.concat({"l1": roni.shift(1), "l2": roni.shift(2)}, axis=1)).dropna()
enso_news = (roni.loc[X.index] - sm.OLS(roni.loc[X.index], X).fit().fittedvalues).rename("enso_news")
enso_news = enso_news / enso_news.std()          # 1 = one-s.d. ENSO surprise (warm / El Nino direction)

# %%
COMS = {"rice_thai_5": "Rice, Thai 5%", "wheat_us_hrw": "Wheat, US HRW", "sugar_world": "Sugar, world",
        "palm_oil": "Palm oil", "soybean_oil": "Soybean oil", "maize": "Maize"}
irfs = {}
for c in COMS:
    df = pd.DataFrame({"y": np.log(pink[c]), "s": enso_news}).dropna().loc["1981":]
    df["date"] = df.index
    irfs[c] = econ.local_projections(df, "y", "s", horizons=range(0, 19), lags=3, cov="hac")
irf_all = pd.concat(irfs, names=["commodity"]).reset_index()
wio.save(irf_all, "lp_enso_news_world_prices", "results")
(100 * irf_all.pivot(index="h", columns="commodity", values="beta")).round(1).iloc[[0, 3, 6, 9, 12, 18]]

# %%
fig, axes = plt.subplots(2, 3, figsize=(10, 5.5), sharex=True, sharey=True)
for ax, (c, label) in zip(axes.flat, COMS.items()):
    r = 100 * irfs[c]
    ax.fill_between(r.index, r["lo"], r["hi"], color=ps.BLUE_RAMP[1], lw=0)
    ax.plot(r.index, r["beta"], color=ps.SERIES[0])
    ax.axhline(0, color=ps.INK_2, lw=0.8)
    ax.set_title(label, fontsize=10)
for ax in axes[1]:
    ax.set_xlabel("Months after shock")
for ax in axes[:, 0]:
    ax.set_ylabel("Price response (%)")
fig.suptitle("World food prices after a one-s.d. El Niño surprise (90% bands, HAC)", x=0.01, ha="left",
             fontsize=12, fontweight="semibold", color=ps.INK)
fig.tight_layout()
ps.save(fig, "05_lp_enso_world_prices")

# %% [markdown]
# ## Part B · India panel: state weather shocks → mandi prices
#
# Inputs: `weather/era5land_dist.parquet` (notebook 01) and `prices/mandi_state_daily.parquet` (notebook 03).
# Shocks per state-month: standardized rainfall anomaly (vs the same calendar month, 1991–2020) and
# heat-day anomaly (days with tmax > 35 C minus the calendar-month mean).

# %%
try:
    wx = wio.load("era5land_dist", "weather")
    mandi = wio.load("mandi_state_daily", "prices")
except FileNotFoundError as e:
    wx = mandi = None
    print("Part B inputs not ready:", e)

# %%
if wx is not None:
    wx["state"] = wx["ADM1_NAME"]
    wx["month"] = wx["date"].values.astype("datetime64[M]")
    st = (wx.assign(hot=wx["tmax_c"] > 35)
            .groupby(["state", "month"]).agg(precip=("precip_mm", "mean"), hot_days=("hot", "mean")))
    st["hot_days"] *= 30                                            # district-average days/month
    st = st.reset_index()
    st["cal_m"] = pd.to_datetime(st["month"]).dt.month
    base = st[pd.to_datetime(st["month"]).dt.year.between(1991, 2020)].groupby(["state", "cal_m"])
    st = st.join(base["precip"].agg(["mean", "std"]).add_prefix("p_"), on=["state", "cal_m"])
    st = st.join(base["hot_days"].mean().rename("h_mean"), on=["state", "cal_m"])
    st["rain_shock"] = (st["precip"] - st["p_mean"]) / st["p_mean"].where(st["p_mean"] > 0.5)  # fractional anomaly
    st["heat_shock"] = st["hot_days"] - st["h_mean"]

    m = mandi.copy()
    m["month"] = m["date"].values.astype("datetime64[M]")
    pm = m.groupby(["commodity", "state", "month"])["modal_price"].mean().reset_index()
    pm["state_g"] = pm["state"].map(lambda s: config.gaul_name(s))
    panel = pm.merge(st, left_on=["state_g", "month"], right_on=["state", "month"], suffixes=("", "_wx"))
    panel["y"] = np.log(panel["modal_price"])
    panel["entity"] = panel["commodity"] + "|" + panel["state"]
    panel["date"] = panel["month"]
    results = {}
    for com in ["Onion", "Tomato", "Potato", "Wheat", "Soyabean"]:
        d = panel[panel.commodity == com]
        if d["entity"].nunique() < 3:
            continue
        for shock in ["rain_shock", "heat_shock"]:
            results[(com, shock)] = econ.local_projections(d, "y", shock, horizons=range(0, 13), entity="entity",
                                                           lags=2, cov="entity")
    if results:
        lp_india = pd.concat(results, names=["commodity", "shock"]).reset_index()
        wio.save(lp_india, "lp_india_weather_mandi", "results")
