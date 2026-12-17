# %% [markdown]
# # 04 · Event studies: weather & policy shocks → prices
#
# **Part A (runs now, global data):** did Indian export restrictions after weather shocks move world prices?
# Market-model abnormal returns for CBOT/KC wheat around the 13 May 2022 wheat export ban (after the March 2022
# heatwave; announced late Friday IST, so the reaction is on day +1, Mon 16 May) and ICE sugar around the
# June 2022 sugar cap. Rice uses Thai 5% (World Bank, monthly) around the 20 Jul 2023 non-basmati ban:
# CBOT rough rice is excluded - it is a US long-grain market, and its continuous front-month series rolls
# July->September on 14-17 Jul 2023 (-6.4%, -14.3%), which sits inside the event window and would fake a
# -22% "reaction". Benchmark = equal-weight basket of the *other* agricultural futures,
# which absorbs common shocks (e.g. the Russia–Ukraine war, dollar moves).
#
# **Part B (needs CEDA mandi data from notebook 03):** seasonal-baseline abnormal price paths for onion
# (Oct–Nov 2019 rain), tomato (Jun–Jul 2023) and wheat (Mar 2022 heat) in Indian mandis.

# %%
import os, sys
if "google.colab" in sys.modules:
    from google.colab import drive; drive.mount("/content/drive")
    os.environ["WXD_ROOT"] = "/content/drive/MyDrive/weather-derivatives"
sys.path.insert(0, os.path.join(os.environ.get("WXD_ROOT", os.path.abspath("..")), "src"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from wxd import config, econ, io as wio, plotstyle as ps
ps.use()
ev = config.events().set_index("id")

# %%
fut = wio.load("global_futures_daily", "prices")
AG = ["wheat_cbot", "wheat_kc", "corn", "soybeans", "soy_oil", "sugar_11", "cotton_2", "coffee"]
ret = np.log(fut[AG]).diff()
ret = ret[ret.abs() < 0.15]                                   # drop roll artefacts / limit-move outliers

def basket_ex(name, exclude=()):
    cols = [c for c in AG if c != name and c not in exclude]
    return ret[cols].mean(axis=1)

cases = [("wheat_export_ban_2022", "wheat_cbot", ("wheat_kc",)),   # exclude the other wheat contract from the benchmark
         ("wheat_export_ban_2022", "wheat_kc", ("wheat_cbot",)),
         ("sugar_export_cap_2022", "sugar_11", ())]
rows, paths = [], {}
for eid, com, excl in cases:
    d = ev.loc[eid, "start"]
    car = econ.market_model_car(ret[com], basket_ex(com, excl), d, est=(-250, -30), win=(-5, 20))
    paths[(eid, com)] = car
    rows.append({"event": eid, "commodity": com, "date": d.date(),
                 "AR_day0_%": 100 * car.loc[0, "ar"], "CAR_0_1_%": 100 * car.loc[0:1, "ar"].sum(),
                 "CAR_-5_+5_%": 100 * car.loc[5, "car"], "t_CAR_+5": car.loc[5, "t_car"],
                 "CAR_-5_+20_%": 100 * car.loc[20, "car"], "t_CAR_+20": car.loc[20, "t_car"]})
car_table = pd.DataFrame(rows).round(2)
wio.save(car_table, "car_policy_events_global", "results")
car_table

# %%
fig, ax = plt.subplots(figsize=(7.5, 4))
show = [("wheat_export_ban_2022", "wheat_cbot", "CBOT wheat · wheat ban 13 May 2022"),
        ("wheat_export_ban_2022", "wheat_kc", "KC wheat · wheat ban 13 May 2022"),
        ("sugar_export_cap_2022", "sugar_11", "ICE sugar · sugar cap 1 Jun 2022")]
for (eid, com, label), color in zip(show, ps.SERIES):
    c = paths[(eid, com)]
    ax.plot(c.index, 100 * c["car"], color=color, label=label)
ax.axvline(0, color=ps.INK_2, lw=0.8, ls=":")
ax.axhline(0, color=ps.GRID, lw=1)
ax.set(xlabel="Trading days relative to announcement", ylabel="Cumulative abnormal return (%)",
       title="World futures after Indian export restrictions")
ax.legend(loc="upper right")
ps.save(fig, "04_car_policy_events")

# %% [markdown]
# ### Thai rice (monthly, World Bank) around the July 2023 ban: deviation from the same months in other years

# %%
pink = wio.load("pink_sheet_monthly", "prices")
rice = np.log(pink["rice_thai_5"].dropna())
win = pd.date_range("2023-01-01", "2024-06-01", freq="MS")
base_years = [y for y in range(2010, 2020)]
base = np.mean([rice.reindex(win - pd.DateOffset(years=2023 - y)).values - rice.get(pd.Timestamp(f"{y}-07-01"))
                for y in base_years], axis=0)
actual = rice.reindex(win).values - rice.loc["2023-07-01"]
thai = pd.DataFrame({"actual": actual, "baseline": base, "abnormal": actual - base}, index=win)
print((100 * thai.loc["2023-07":"2023-12"]).round(1))

# %% [markdown]
# ## Part B · Indian mandi prices around weather events (needs notebook 03 India data)

# %%
try:
    mandi = wio.load("mandi_national_daily", "prices")
except FileNotFoundError:
    mandi = None
    print("mandi_national_daily not found yet - download CEDA data and run notebook 03")

# %%
if mandi is not None:
    weather_cases = [("unseasonal_rain_oct_nov_2019", "Onion"), ("tomato_shock_jun_jul_2023", "Tomato"),
                     ("heatwave_mar_apr_2022", "Wheat"), ("heatwave_may_jun_2024", "Onion"),
                     ("heatwave_may_jun_2024", "Potato")]
    out = {}
    for eid, com in weather_cases:
        p = mandi[mandi.commodity == com].set_index("date")["modal_price"]
        out[(eid, com)] = econ.seasonal_abnormal_path(p, ev.loc[eid, "start"], pre=-30, post=120,
                                                      exclude=[ev.loc[eid, "start"].year + 1])
    summary = pd.DataFrame({k: {"abn_+30d_%": 100 * v.loc[30, "abnormal"], "abn_+60d_%": 100 * v.loc[60, "abnormal"],
                                "abn_+90d_%": 100 * v.loc[90, "abnormal"], "z_+60d": v.loc[60, "z"],
                                "n_base_years": v.attrs["n_baseline_years"]} for k, v in out.items()}).T.round(2)
    wio.save(summary.reset_index(), "abnormal_mandi_weather_events", "results")
    summary
