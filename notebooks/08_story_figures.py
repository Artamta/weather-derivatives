# %% [markdown]
# # 08 · The project in simple pictures
#
# One message per figure, plain units (₹/kg, °C, mm), the title states the takeaway.
#
# 1. Rain at harvest → onion prices (Nashik rain + national onion price)
# 2. Tomato 2023 vs normal years
# 3. Wheat 2022: hot March → India → world
# 4. El Niño → palm oil
# 5. How a weather contract pays (Delhi heat)
# 6. How its value moves as the season unfolds (2024)
# 7. When forecasts help (wheat heat contract)
# 8. Mumbai rain contract (RAINMUMBAI replica) and why the data source matters
#
# Data: WFP/HDX India retail prices (monthly; ~50-170 cities 2012-Jul 2023, 5 zonal averages from Aug 2023),
# World Bank Pink Sheet, CBOT futures, NOAA RONI, ERA5-Land/ERA5 station series (interim; GEE/IMD later).

# %%
import os, sys
if "google.colab" in sys.modules:
    from google.colab import drive; drive.mount("/content/drive")
    os.environ["WXD_ROOT"] = "/content/drive/MyDrive/weather-derivatives"
sys.path.insert(0, os.path.join(os.environ.get("WXD_ROOT", os.path.abspath("..")), "src"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.dates as mdates
from wxd import config, indices, io as wio, plotstyle as ps, pricing
ps.use()
GREY, GREY_LIGHT = "#b4b2aa", "#dddbd4"
HOT, COOL, MAIN = ps.SERIES[7], ps.SERIES[0], ps.SERIES[0]
ZONE_SWITCH = pd.Timestamp("2023-08-01")

nat = wio.load("wfp_india_national_monthly", "prices")
price = nat.pivot(index="date", columns="commodity", values="price")
pts = wio.load("points_era5land_daily", "weather")
series = lambda point, var: pts[pts.point == point].set_index("date")[var].asfreq("D")
facts = {}                                                   # numbers quoted in titles/captions


def zone_note(ax):
    """Shade the period where WFP publishes only five zonal averages (not comparable city panel)."""
    ax.axvspan(ZONE_SWITCH, pd.Timestamp("2026-12-31"), color=GREY_LIGHT, alpha=0.35, lw=0)
    ax.text(ZONE_SWITCH, ax.get_ylim()[1] * 0.97, "  from Aug 2023: 5 zonal averages", fontsize=8, color=ps.INK_2, va="top")


def footnote(fig, text):
    fig.text(0.01, -0.02, text, fontsize=8.5, color=ps.INK_2, ha="left", va="top")


rupees_k = plt.FuncFormatter(lambda x, _: f"₹{x / 1000:,.0f}k")

# %% [markdown]
# ## 1 · Rain at harvest time → onion prices

# %%
nashik = series("onion_nashik", "precip_mm")
on = nashik[nashik.index.month.isin([10, 11])]
oct_nov = on.groupby(on.index.year).sum().loc[2005:2025]
normal = oct_nov.loc[1991 - 1:2020].mean() if 1991 in oct_nov.index else oct_nov.loc[:2020].mean()
onion = price["Onions"].loc["2012":]
peak_date = onion.loc["2019-09-01":"2020-02-01"].idxmax()
facts["onion_jun_2019"], facts["onion_peak_2019"] = onion.loc["2019-06-01"], onion.loc[peak_date]
facts["onion_peak_month"] = peak_date.strftime("%b %Y")
facts["nashik_octnov_2019"], facts["nashik_octnov_normal"] = oct_nov.loc[2019], oct_nov.loc[:2020].mean()

fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=False, gridspec_kw={"height_ratios": [1, 1.4]})
yrs = oct_nov.loc[2012:2025]
a1.bar(yrs.index, yrs.values, color=[HOT if y == 2019 else ps.BLUE_RAMP[2] for y in yrs.index], width=0.7)
a1.axhline(facts["nashik_octnov_normal"], color=ps.INK_2, lw=1, ls="--")
ps.direct_label(a1, 2011.6, facts["nashik_octnov_normal"], "normal", dy=7, dx=0)
a1.set(title="Nashik (onion belt) rain in Oct–Nov, the harvest months (mm)", xlim=(2011.4, 2025.6))
a1.set_xticks(range(2012, 2026, 2))
a2.plot(onion.index, onion.values, color=MAIN)
a2.annotate(f"{facts['onion_peak_month']}: ₹{facts['onion_peak_2019']:.0f}/kg\n(₹{facts['onion_jun_2019']:.0f} in June 2019)",
            (peak_date, facts["onion_peak_2019"]), xytext=(18, -8), textcoords="offset points",
            fontsize=9, color=ps.INK, arrowprops=dict(arrowstyle="-", color=ps.INK_2, lw=0.8))
a2.set(title="Onion retail price, India average (₹/kg)", ylim=(0, None))
a2.xaxis.set_major_locator(mdates.YearLocator(2)); a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
zone_note(a2)
fig.suptitle(f"Heavy rain at harvest time (2019) ruined onions in the field and in storage → price rose "
             f"{facts['onion_peak_2019'] / facts['onion_jun_2019']:.0f}×",
             x=0.01, ha="left", fontsize=12, fontweight="semibold", color=ps.INK)
footnote(fig, "Other spikes have other weather causes (e.g. 2013 after the 2012 Maharashtra drought; 2015 after spring "
              "hailstorms) - each is a separate event to test.")
fig.tight_layout()
ps.save(fig, "08_1_onion_rain")

# %% [markdown]
# ## 2 · Tomato 2023 against normal years

# %%
tom = price["Tomatoes"]
fig, ax = plt.subplots(figsize=(8.5, 4.2))
for y in range(2013, 2023):
    s = tom.loc[str(y)]
    ax.plot(s.index.month, s.values, color=GREY, lw=1)
s23 = tom.loc["2023"]
ax.plot(s23.index.month, s23.values, color=HOT, lw=2.5)
normal_jul = tom[tom.index.month == 7].loc["2013":"2022"].mean()
facts["tomato_jul_2023"], facts["tomato_jul_normal"] = tom.loc["2023-07-01"], normal_jul
ps.direct_label(ax, 7, facts["tomato_jul_2023"], f"July 2023: ₹{facts['tomato_jul_2023']:.0f}/kg", dx=8)
ps.direct_label(ax, 12, s23.iloc[-1], "2023", dx=6, dy=6)
ps.direct_label(ax, 12, tom.loc["2013":"2022"][tom.loc["2013":"2022"].index.month == 12].mean(), "2013–2022\n(each grey line = 1 year)", dx=6, dy=-14)
ax.set_xticks(range(1, 13)); ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.set(ylabel="₹ per kg (India average)", ylim=(0, None), xlim=(0.7, 13.8),
       title=f"Tomato: a heatwave then floods made July 2023 cost {facts['tomato_jul_2023'] / normal_jul:.1f}× a normal July")
ps.save(fig, "08_2_tomato_2023")

# %% [markdown]
# ## 3 · Wheat 2022: a hot March in India → Indian prices → world prices

# %%
wheat_pts = [p for p in config.regions()["points"] if p.startswith("wheat_")]
belt = pd.concat({p: series(p, "tmax_c") for p in wheat_pts}, axis=1).mean(axis=1)
win = lambda y: belt.loc[f"{y}-02-15":f"{y}-04-30"]
clim = pd.DataFrame({y: win(y).values[:len(win(2022))] for y in range(1991, 2021)}, index=win(2022).index)
q10, q50, q90 = clim.quantile(0.1, axis=1), clim.median(axis=1), clim.quantile(0.9, axis=1)
facts["wheat_mar2022_anom"] = (belt.loc["2022-03-01":"2022-04-15"] - q50.loc["2022-03-01":"2022-04-15"]).mean()
fut = wio.load("global_futures_daily", "prices")["wheat_cbot"].loc["2021-07-01":"2022-12-31"] / 100   # US$/bushel

fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1.15, 1, 1.15]})
ax = axes[0]
ax.fill_between(q10.index, q10, q90, color=GREY_LIGHT, lw=0)
ax.plot(q50.index, q50, color=GREY, lw=1)
ax.plot(win(2022).index, win(2022).values, color=HOT)
ax.axhline(35, color=ps.INK_2, lw=0.8, ls=":")
ps.direct_label(ax, win(2022).index[3], 35, "35 °C: grain damage", dy=7, dx=0)
ps.direct_label(ax, q90.index[-1], q90.iloc[-1], "normal range", dx=-70, dy=12)
ax.set(title="① Wheat belt daily max temp (°C)", ylabel="°C")
ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ps.direct_label(ax, pd.Timestamp("2022-03-20"), win(2022).loc["2022-03-20"], "2022", dy=10, dx=-8)

ax = axes[1]
w = price["Wheat flour"].loc["2021-01-01":"2023-07-01"]
ax.plot(w.index, w.values, color=MAIN)
ax.axvline(pd.Timestamp("2022-05-13"), color=ps.INK_2, lw=0.8, ls="--")
ps.direct_label(ax, pd.Timestamp("2022-05-13"), w.min() + 0.3, "export ban\n13 May 2022", dx=4)
ax.set(title="② Atta (wheat flour) retail, India (₹/kg)")
ax.xaxis.set_major_locator(mdates.MonthLocator((1, 7))); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

ax = axes[2]
ax.plot(fut.index, fut.values, color=MAIN, lw=1.6)
for d, lab, x_off, y in [("2022-02-24", "Russia invades\nUkraine", -4, 13.9), ("2022-05-13", "India bans\nexports", 4, 6.6)]:
    ax.axvline(pd.Timestamp(d), color=ps.INK_2, lw=0.8, ls="--")
    ax.text(pd.Timestamp(d) + pd.Timedelta(days=x_off * 2), y, lab, fontsize=9, color=ps.INK_2,
            ha="right" if x_off < 0 else "left", va="center")
ax.set(title="③ World wheat price, Chicago (US$/bushel)")
ax.xaxis.set_major_locator(mdates.MonthLocator((1, 7))); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
fig.suptitle(f"Wheat 2022: Mar–mid-Apr was {facts['wheat_mar2022_anom']:.1f} °C hotter than normal → smaller harvest → "
             "India banned exports → world price jumped again (on top of the war shock)",
             x=0.01, ha="left", fontsize=11, fontweight="semibold", color=ps.INK)
fig.tight_layout()
ps.save(fig, "08_3_wheat_2022")

# %% [markdown]
# ## 4 · El Niño → palm oil (India's biggest edible-oil import)

# %%
roni = wio.load("climate_indices_monthly", "indices")["roni"].loc["2000":]
palm = wio.load("pink_sheet_monthly", "prices")["palm_oil"].loc["2000":]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [1, 1.5]})
cols = np.where(roni > 0.5, HOT, np.where(roni < -0.5, COOL, GREY_LIGHT))
a1.bar(roni.index, roni.values, width=31, color=cols)
a1.set(title="ENSO index (red = El Niño, blue = La Niña)", ylabel="°C anomaly")
a1.grid(False)
nino_peaks = {"2009-12": "2009–10", "2015-12": "2015–16", "2023-12": "2023–24"}
a2.plot(palm.index, palm.values, color=MAIN)
for m, lab in nino_peaks.items():
    t0 = pd.Timestamp(m + "-01")
    a2.axvspan(t0, t0 + pd.DateOffset(months=12), color=HOT, alpha=0.08, lw=0)
    a2.text(t0, a2.get_ylim()[1] if False else palm.max() * 0.98, " year after\n El Niño peak", fontsize=8, color=ps.INK_2, va="top")
for d, lab in [("2008-03-01", "2008: global\ncommodity boom"), ("2022-03-01", "2022: war + Indonesia\nexport ban")]:
    a2.annotate(lab, (pd.Timestamp(d), palm.loc[d]), xytext=(-12, 0), textcoords="offset points", ha="right",
                fontsize=8, color=ps.INK_2, va="center")
a1.text(pd.Timestamp("2026-10-01"), 2.3, "now: strong\nEl Niño ", fontsize=8, color=ps.INK_2, ha="right", va="top")
a2.set(title="World palm oil price (US$/tonne)", ylim=(0, None))
fig.suptitle("Palm oil tends to climb in the 6–18 months after an El Niño (drought in Indonesia/Malaysia)",
             x=0.01, ha="left", fontsize=12, fontweight="semibold", color=ps.INK)
fig.tight_layout()
ps.save(fig, "08_4_elnino_palm")

# %% [markdown]
# ## 5 · How a weather contract pays: Delhi summer heat (cooling degree days)
# Each day, CDD = how many °C the daily mean is above 24 °C. Add them up over May–June.
# The contract pays ₹1,000 for every CDD above the strike (the "normal" level).

# %%
TICK = 1000
tmean = series("delhi_safdarjung", "tmean_c")
cdd = indices.seasonal(indices.cdd(tmean, 24.0), "05-01", "06-30", lambda g: g.sum()).loc[1981:2026]   # same window as notebook 07
burn = pricing.burn_analysis(cdd, "call", "p50", tick=TICK, detrend=True, to_year=2027, principle="sd", lam=0.2)
K = burn["strike"]
facts.update(cdd_strike=K, cdd_fair=burn["expected"], cdd_premium=burn["premium"], cdd_2024_pay=(cdd.loc[2024] - K) * TICK)
fig, ax = plt.subplots(figsize=(10, 4.3))
gap = cdd - K
ax.bar(gap.index, gap.values, color=np.where(gap.values > 0, HOT, ps.BLUE_RAMP[1]), width=0.75)
ax.axhline(0, color=ps.INK, lw=1)
ax.annotate(f"2024 heatwave: pays ₹{facts['cdd_2024_pay']:,.0f}", (2024, gap.loc[2024]), xytext=(-10, 12),
            textcoords="offset points", ha="right", fontsize=9, color=ps.INK)
ax.set(ylabel=f"CDD above / below strike\n(strike = {K:.0f}, a typical May–June)", xlim=(1980, 2027),
       title=f"Red summers were hotter than the strike → the contract pays ₹{TICK:,} per CDD above it")
footnote(fig, f"Fair price = average payout over history ≈ ₹{burn['expected']:,.0f}; a seller adds a risk margin → "
              f"≈ ₹{burn['premium']:,.0f}. CDD: each day, degrees the daily mean is above 24 °C, summed over May–June.")
ps.save(fig, "08_5_delhi_cdd_contract")

# %% [markdown]
# ## 6 · The same contract's value as the 2024 season unfolds

# %%
t = wio.load("trajectory_delhi_cdd_2024", "results").set_index("valuation_date")
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.fill_between(t.index, TICK * t["q05"], TICK * t["q95"], color=ps.BLUE_RAMP[0], lw=0)
ax.plot(t.index, TICK * t["expected"], color=MAIN)
real = TICK * t["realized"].iloc[0]
ax.axhline(real, color=HOT, lw=1.5, ls="--")
ax.axvline(pd.Timestamp("2024-05-01"), color=ps.INK_2, lw=0.8, ls=":")
notes = [("2024-02-15", "Feb–Apr: only history\n+ El Niño outlook known"), ("2024-05-03", "May 1: season starts,\nhot days start counting"),
         ("2024-06-03", "June heatwave:\nvalue shoots up")]
for d, txt in notes:
    d = pd.Timestamp(d)
    v = TICK * t["expected"].iloc[t.index.get_indexer([d], method="nearest")[0]]
    ax.annotate(txt, (d, v), xytext=(0, 45), textcoords="offset points", fontsize=8.5, color=ps.INK, ha="center",
                arrowprops=dict(arrowstyle="-", color=ps.INK_2, lw=0.8))
ps.direct_label(ax, t.index[0], real, f"what it finally paid: ₹{real:,.0f}", dy=9, dx=0)
ax.yaxis.set_major_formatter(rupees_k)
ax.set(ylabel="Fair value of the contract", ylim=(0, None),
       title="Line = fair value on each date; band = range of likely outcomes. Information arrives → value moves")
ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ps.save(fig, "08_6_value_through_2024")

# %% [markdown]
# ## 7 · When do forecasts help? (wheat heat contract, 1 Mar – 15 Apr)

# %%
pv = wio.load("potential_value_ladder", "results")
pv = pv[pv.contract == "wheat_heat_call"].pivot(index="lead_days", columns="level", values="crps_skill")
moments = [(15, "2 weeks\nbefore season"), (0, "season\nstarts"), (-15, "15 days\ninto season"), (-30, "30 days\ninto season")]
xs = np.arange(len(moments))
fig, ax = plt.subplots(figsize=(8.5, 4.2))
for k, (lvl, lab, col) in enumerate([("oracle medium-range (15 d)", "perfect 15-day forecast", ps.SERIES[0]),
                                     ("oracle S2S (46 d)", "perfect 6-week (S2S) forecast", ps.SERIES[1])]):
    vals = [100 * pv.loc[m, lvl] for m, _ in moments]
    x = xs + (k - 0.5) * 0.36
    ax.bar(x, vals, width=0.34, color=col, label=lab)
    for xi, v in zip(x, vals):
        ax.text(xi, max(v, 0) + 1.5, f"{v:.0f}%", ha="center", fontsize=8.5, color=ps.INK_2)
ax.set_xticks(xs); ax.set_xticklabels([m[1] for m in moments])
ax.set(ylabel="Pricing error removed (%)", ylim=(0, 112),
       title="Wheat heat contract: a forecast only helps once it reaches the hot late-March–April days")
ax.legend(loc="upper left")
enso = 100 * pv.loc[[m for m, _ in moments], "ENSO-weighted"]
footnote(fig, "Best case: these forecasts are exactly right (an upper limit; real ECMWF forecasts come next). "
              f"El Niño/La Niña outlook: {enso.min():.0f}% to {enso.max():.0f}% (no help, slightly worse).")
ps.save(fig, "08_7_when_forecasts_help")

# %% [markdown]
# ## 8 · Mumbai rain contract (RAINMUMBAI replica): ₹50 per mm above/below normal June–September rain

# %%
mum = pd.concat({p: series(p, "precip_mm") for p in ["mumbai_santacruz", "mumbai_colaba"]}, axis=1).mean(axis=1)
dev = indices.cumulative_deviation(mum, "06-01", "09-30", (1991, 2020)).loc[1991:2026]
lpa = indices.long_period_average(mum, "06-01", "09-30", (1991, 2020))
facts["mumbai_lpa_era5"], facts["mumbai_dev_sd"] = lpa, dev.std()
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.bar(dev.index, dev.values, color=np.where(dev.values >= 0, COOL, HOT), width=0.75)
ax.axhline(0, color=ps.INK_2, lw=0.8)
ax.annotate("2005: the 26 Jul flood (~944 mm in one day at\nSantacruz) shows as only ~70 mm in ERA5",
            (2005, dev.loc[2005]), xytext=(-6, 40), textcoords="offset points", ha="center", fontsize=8.5,
            color=ps.INK, arrowprops=dict(arrowstyle="-", color=ps.INK_2, lw=0.8))
ax.set(ylabel="mm vs normal (× ₹50 = payout per lot)", xlim=(1990, 2027),
       title=f"Blue years: buyer of the rain contract gains; red: seller gains. Typical swing ±{dev.std():.0f} mm "
             f"= ±₹{50 * dev.std():,.0f} per lot")
footnote(fig, "Reanalysis (ERA5) rainfall shown. It badly misses Mumbai's extreme days, so a real contract must be "
              "priced on IMD station data (next step).")
ps.save(fig, "08_8_mumbai_rain_contract")

# %%
pd.Series(facts).round(1)
