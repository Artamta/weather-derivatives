# %% [markdown]
# # 06 · Pricing the anchor contracts
#
# | Contract | Index | Data used here | Upgrade path |
# |---|---|---|---|
# | Delhi CDD (May–Jun, base 24 °C) | Σ max(Tmean − 24, 0) | ERA5-Land at Safdarjung (Open-Meteo) | GEE point export; Grid-India demand for hedge test |
# | Wheat heat call (1 Mar–15 Apr) | days with Tmax > 35 °C, mean of 4 wheat-belt points | ERA5-Land points | GEE crop-area-weighted districts (ICRISAT weights) |
# | RAINMUMBAI replica (JJAS) | cumulative rain − 1991–2020 LPA, ₹50/mm | ERA5 (0.25°) Santacruz+Colaba | **IMD** station/grid (notebook 02) — ERA5 misses Mumbai extremes |
#
# Each contract is priced two ways: burn analysis on detrended history, and Monte Carlo from a fitted daily model
# (seasonal AR for temperature = discrete Alaton/Benth CAR; Markov-gamma for rain).
#
# **Model finding:** a plain daily AR(p) fitted to the whole year under-prices heat-threshold contracts. It
# under-states the interannual spread of seasonal means (wheat belt 1.22 vs 1.60 C) and misses faster spring
# warming. Adding (i) a monthly AR(1) slow component (`monthly_lf`) and (ii) a seasonally varying trend
# (`k_trend=2`) matches Delhi CDD and narrows (but does not close) the wheat heat-day tail gap (section 2b).

# %%
import os, sys
if "google.colab" in sys.modules:
    from google.colab import drive; drive.mount("/content/drive")
    os.environ["WXD_ROOT"] = "/content/drive/MyDrive/weather-derivatives"
sys.path.insert(0, os.path.join(os.environ.get("WXD_ROOT", os.path.abspath("..")), "src"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from wxd import config, indices, io as wio, plotstyle as ps, pricing
ps.use()
C = config.contracts()
pts = wio.load("points_era5land_daily", "weather")
series = lambda point, var: pts[pts.point == point].set_index("date")[var].asfreq("D")
TARGET = 2027                                                     # season being priced
HIST = (1981, 2026)

# %% [markdown]
# ## 1 · Delhi CDD

# %%
spec = C["delhi_cdd"]
tmean = series("delhi_safdarjung", "tmean_c")
per = spec["period"]
cdd_hist = indices.seasonal(indices.cdd(tmean, spec["base_temp"]), per["start"], per["end"], lambda g: g.sum())
burn = pricing.burn_analysis(cdd_hist.loc[HIST[0]:HIST[1]], "call", spec["strike"], spec["tick"], detrend=True,
                             to_year=TARGET, principle="sd", lam=0.2)
MODEL_KW = dict(p=3, k_mean=6, k_vol=4, monthly_lf=True, k_trend=2)
model = pricing.SeasonalAR(**MODEL_KW).fit(tmean.loc[:f"{HIST[1]}-12-31"])
dates = pd.date_range(f"{TARGET}-{per['start']}", f"{TARGET}-{per['end']}")
paths = model.simulate(dates, n_paths=20_000, burn_in=90, seed=1)
mc = pricing.mc_price(paths, pricing.make_index_fn("cdd", base_temp=spec["base_temp"]), "call", burn["strike"],
                      spec["tick"], principle="sd", lam=0.2)
cdd_table = pd.DataFrame({
    "burn (detrended)": {k: burn[k] for k in ["strike", "expected", "sd", "prob_payout", "premium"]},
    "two-timescale AR MC": {k: mc[k] for k in ["strike", "expected", "sd", "prob_payout", "premium"]}}).round(2)
cdd_table.loc["index mean"] = [burn["index"].mean(), mc["index"].mean()]
cdd_table.loc["index sd"] = [burn["index"].std(), mc["index"].std()]
print("phi:", model.params_["phi"].round(3), "| monthly rho:", round(model.params_["lf_rho"], 2))
cdd_table.round(1)

# %%
sens = {}
for base in [22.0] + [spec["base_temp"]] + [26.0]:
    h = indices.seasonal(indices.cdd(tmean, base), per["start"], per["end"], lambda g: g.sum()).loc[HIST[0]:HIST[1]]
    b = pricing.burn_analysis(h, "call", "p50", detrend=True, to_year=TARGET)
    sens[base] = {"index_mean": b["index"].mean(), "strike_p50": b["strike"], "expected_payoff": b["expected"],
                  "premium_sd20": b["premium"]}
pd.DataFrame(sens).T.round(1)

# %% [markdown]
# ## 2 · Wheat heat call (grain filling, 1 Mar – 15 Apr)

# %%
spec = C["wheat_heat_call"]
per = spec["period"]
wheat_pts = [p for p in config.regions()["points"] if p.startswith("wheat_")]
tmax_belt = pd.concat({p: series(p, "tmax_c") for p in wheat_pts}, axis=1).mean(axis=1)
heat = indices.seasonal(tmax_belt, per["start"], per["end"], lambda g: indices.exceedance_days(g, spec["threshold"]))
ddays = indices.seasonal(tmax_belt, per["start"], per["end"], lambda g: indices.degree_days_above(g, 34.0))
wb = pricing.burn_analysis(heat.loc[HIST[0]:HIST[1]], "call", spec["strike"], spec["tick"], detrend=True, to_year=TARGET)
print("hot days by year (top 6):", heat.sort_values(ascending=False).head(6).to_dict())
print({k: round(wb[k], 2) for k in ["strike", "expected", "sd", "prob_payout", "premium"]})
wm = pricing.SeasonalAR(**MODEL_KW).fit(tmax_belt.loc[:f"{HIST[1]}-12-31"])
wd = pd.date_range(f"{TARGET}-{per['start']}", f"{TARGET}-{per['end']}")
wmc = pricing.mc_price(wm.simulate(wd, 20_000, burn_in=90, seed=2),
                       pricing.make_index_fn("exceedance_days", threshold=spec["threshold"]), "call", wb["strike"])
print("MC:", {k: round(wmc[k], 2) for k in ["strike", "expected", "sd", "prob_payout", "premium"]})
print("P(index >= 2022 level) model:", round(float((wmc["index"] >= heat.loc[2022]).mean()), 3),
      "| burn freq:", round(float((wb["index"] >= heat.loc[2022]).mean()), 3))

# %% [markdown]
# ### 2b · Why the model specification matters for threshold contracts

# %%
hist_adj = pricing.detrend_linear(heat.loc[HIST[0]:HIST[1]], TARGET)
season_sd_obs = pricing.detrend_linear(indices.seasonal(tmax_belt, per["start"], per["end"], lambda g: g.mean())
                                       .loc[HIST[0]:HIST[1]]).std()
ladder = {"history (detrended)": {"mean_hot_days": hist_adj.mean(), "sd_hot_days": hist_adj.std(),
                                  "season_mean_sd_C": season_sd_obs, "P(>=2022)": np.mean(hist_adj >= heat.loc[2022])}}
for label, kw in [("AR(3)", dict(p=3, k_mean=6, k_vol=4)),
                  ("+ monthly slow component", dict(p=3, k_mean=6, k_vol=4, monthly_lf=True)),
                  ("+ seasonal trend (full)", MODEL_KW)]:
    mm = pricing.SeasonalAR(**kw).fit(tmax_belt.loc[:f"{HIST[1]}-12-31"])
    pp = mm.simulate(wd, 20_000, burn_in=90, seed=4)
    hd = (pp > spec["threshold"]).sum(axis=1)
    ladder[label] = {"mean_hot_days": hd.mean(), "sd_hot_days": hd.std(), "season_mean_sd_C": pp.mean(axis=1).std(),
                     "P(>=2022)": np.mean(hd >= heat.loc[2022])}
model_ladder = pd.DataFrame(ladder).T.round(3)
wio.save(model_ladder.reset_index(), "wheat_heat_model_ladder", "results")
model_ladder

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
yrs = heat.loc[HIST[0]:HIST[1]]
colors = [ps.SERIES[1] if y == 2022 else ps.BLUE_RAMP[3] for y in yrs.index]
ax.bar(yrs.index, yrs.values, color=colors, width=0.8)
ax.axhline(wb["strike"], color=ps.INK_2, lw=1, ls="--")
ps.direct_label(ax, yrs.index[0] - 0.4, wb["strike"], f"strike p70 (detrended) = {wb['strike']:.1f} d", dy=8, dx=0)
ps.direct_label(ax, 2022, yrs.loc[2022], "2022", dx=-12, dy=8)
ax.set(ylabel="Days Tmax > 35 °C", title="Wheat-belt heat days, 1 Mar – 15 Apr (ERA5-Land, 4-point mean)")
ps.save(fig, "06_wheat_heat_days")

# %% [markdown]
# ## 3 · RAINMUMBAI replica (swap, ₹50/mm on JJAS deviation from 1991–2020 LPA)

# %%
spec = C["rainmumbai_replica"]
per = spec["period"]
rain = pd.concat({p: series(p, "precip_mm") for p in spec["location"]}, axis=1).mean(axis=1)
if rain.notna().sum() > 1000:
    dev = indices.cumulative_deviation(rain, per["start"], per["end"], tuple(spec["lpa_years"]))
    lpa = indices.long_period_average(rain, per["start"], per["end"], tuple(spec["lpa_years"]))
    pay = pricing.payoff(dev.values, "swap", 0.0, spec["tick"])
    rm = pricing.MarkovGammaRain(wet_mm=1.0).fit(rain.loc[:f"{HIST[1]}-12-31"])
    sim = rm.simulate(pd.date_range(f"{TARGET}-06-01", f"{TARGET}-09-30"), 20_000, seed=3)
    sim_dev = sim.sum(axis=1) - lpa
    rain_table = pd.DataFrame({
        "ERA5 burn 1981-2026": {"LPA_mm": lpa, "dev_sd_mm": dev.std(), "payoff_sd_Rs_per_lot": pay.std(),
                                "worst_payout_Rs": pay.min(), "best_payout_Rs": pay.max()},
        "Markov-gamma MC": {"LPA_mm": lpa, "dev_sd_mm": sim_dev.std(), "payoff_sd_Rs_per_lot": 50 * sim_dev.std(),
                            "worst_payout_Rs": 50 * np.quantile(sim_dev, 0.01), "best_payout_Rs": 50 * np.quantile(sim_dev, 0.99)}})
    print("ERA5 JJAS LPA at Mumbai:", round(lpa), "mm (IMD Santacruz normal is roughly 2,000+ mm: expect large basis)")
    print(rain_table.round(0))
else:
    print("precipitation not yet available in points parquet")

# %% [markdown]
# ## 4 · Hedge effectiveness (once exposures exist)
# * Delhi CDD ↔ Grid-India northern-region peak demand (robbieandrew.github.io/india daily CSV, 2013→).
# * Wheat heat call ↔ ICRISAT district wheat yield (detrended) in Punjab/Haryana/UP/MP.
# `pricing.hedge_effectiveness(exposure, payoffs, premium)` returns variance reduction and tail (CVaR) improvement.
