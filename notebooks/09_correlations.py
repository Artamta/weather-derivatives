# %% [markdown]
# # 09 · Weather ↔ prices ↔ electricity: simple correlation pictures
#
# **How to read a correlation (r):** 0 = no link, +1 = move perfectly together, −1 = perfectly opposite.
# We use a *rank* correlation (Spearman): it only asks "do years with more rain have bigger price jumps?", so a single
# extreme year (like onion 2019, +400%) cannot create the link on its own.
# Rough guide here: |r| ≥ 0.5 strong, 0.3–0.5 possible, < 0.3 no clear link. With few years, even r = 0.4 can be luck,
# so each chart also says how many years it uses and whether the link is "statistically solid" (p < 0.05).
#
# **Seasons are removed first.** Prices and temperatures both follow the calendar (tomatoes are always dearer in July,
# Mays are always hot). So each test compares *one season across many years* (e.g. "how much did onion rise Sep→Dec
# in this year?" vs "how much did it rain at harvest in this year?"). Electricity is compared with that year's normal
# demand so that India's 5%/year demand growth does not create a fake link.
#
# The weather drivers were chosen from crop science *before* looking at results (no searching for the best fit).

# %%
import os, sys
if "google.colab" in sys.modules:
    from google.colab import drive; drive.mount("/content/drive")
    os.environ["WXD_ROOT"] = "/content/drive/MyDrive/weather-derivatives"
sys.path.insert(0, os.path.join(os.environ.get("WXD_ROOT", os.path.abspath("..")), "src"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.dates as mdates
from scipy import stats
from wxd import indices, io as wio, plotstyle as ps
ps.use()
GREY, GREY_LIGHT = "#b4b2aa", "#dddbd4"
CROP = {"Onions": ps.SERIES[0], "Tomatoes": ps.SERIES[1], "Potatoes": ps.SERIES[2], "Wheat flour": ps.SERIES[3]}
LABEL = {"Onions": "Onion", "Tomatoes": "Tomato", "Potatoes": "Potato", "Wheat flour": "Atta (wheat flour)"}
ZONE_SWITCH = pd.Timestamp("2023-08-01")

price = wio.load("wfp_india_national_monthly", "prices").pivot(index="date", columns="commodity", values="price")
pts = wio.load("points_era5land_daily", "weather")
S = lambda p, v: pts[pts.point == p].set_index("date")[v].asfreq("D")
grid = wio.load("grid_india_daily", "power")
results = []


def footnote(fig, text):
    fig.text(0.01, -0.02, text, fontsize=8.5, color=ps.INK_2, ha="left", va="top")


def strength(r, p):
    if abs(r) >= 0.5 and p < 0.05:
        return "strong link"
    if abs(r) >= 0.3:
        return "possible link" if p >= 0.05 else "moderate link"
    return "no clear link"


def change(series, m0, m1, next_year=False):
    """% price change from month m0 to month m1 (of the same or the next year), one value per year."""
    out = {}
    for y in range(1995, 2027):
        a, b = f"{y}-{m0:02d}-01", f"{y + next_year}-{m1:02d}-01"
        if a in series.index and b in series.index and pd.notna(series[a]) and pd.notna(series[b]):
            out[y] = 100 * (series[b] / series[a] - 1)
    return pd.Series(out)


def year_scatter(ax, x, y, color, xlabel, ylabel, highlight=(), label_years=()):
    d = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
    r, p = stats.spearmanr(d.x, d.y)
    slope, icept = np.polyfit(d.x, d.y, 1)
    xs = np.linspace(d.x.min(), d.x.max(), 50)
    ax.plot(xs, icept + slope * xs, color=GREY, lw=1.5, ls="--")
    ax.scatter(d.x, d.y, s=60, color=color, edgecolor=ps.SURFACE, linewidth=1.5, zorder=3)
    for yr in set(highlight) | set(label_years):
        if yr in d.index:
            ax.annotate(str(yr), (d.x[yr], d.y[yr]), xytext=(6, 4), textcoords="offset points", fontsize=9, color=ps.INK)
    ax.axhline(0, color=ps.INK_2, lw=0.6)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    return d, r, p

# %% [markdown]
# ## 1 · Everyday food prices, 2012–2026: which ones jump?

# %%
fig, axes = plt.subplots(2, 2, figsize=(11, 5.6), sharex=True)
for ax, (c, col) in zip(axes.flat, CROP.items()):
    s = price[c].loc["2012":]
    ax.plot(s.index, s.values, color=col)
    ax.axvspan(ZONE_SWITCH, pd.Timestamp("2026-12-31"), color=GREY_LIGHT, alpha=0.35, lw=0)
    if c == "Wheat flour":
        a, b = s.loc["2012-01-01"], s.loc["2023-07-01"]
        growth = 100 * ((b / a) ** (1 / 11.5) - 1)
        ax.text(pd.Timestamp("2012-06-01"), s.max() * 1.02, f"steady rise, ~{growth:.0f}% a year", fontsize=8.5,
                color=ps.INK, va="bottom")
    else:
        top = s.loc[:"2023-07"].idxmax()
        ax.annotate(f"peak ₹{s[top]:.0f}\n{top:%b %Y}", (top, s[top]), xytext=(8, -6), textcoords="offset points",
                    fontsize=8.5, color=ps.INK, va="top")
    ax.set_title(f"{LABEL[c]} (₹/kg)", fontsize=10)
    ax.set_ylim(0, s.max() * 1.15)
    ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.suptitle("Onion and tomato prices spike again and again; potato less; atta (wheat flour) rises slowly and steadily",
             x=0.01, ha="left", fontsize=12, fontweight="semibold", color=ps.INK)
fig.tight_layout()
footnote(fig, "India average retail price (WFP/UN from Indian govt data, ~50–170 cities). Grey zone: from Aug 2023 only 5 "
              "zonal averages are published.")
ps.save(fig, "09_1_food_prices")

# %% [markdown]
# ## 2 · When in the year do prices usually rise?

# %%
fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
months = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
for ax, (c, col) in zip(axes, CROP.items()):
    s = price[c].loc["2012":"2023-07"].dropna()
    rel = 100 * (s / s.groupby(s.index.year).transform("mean") - 1)        # % above/below that year's average
    by_m = rel.groupby(rel.index.month)
    lo, mid, hi = by_m.quantile(0.2), by_m.median(), by_m.quantile(0.8)
    ax.fill_between(range(1, 13), lo, hi, color=col, alpha=0.18, lw=0)
    ax.plot(range(1, 13), mid, color=col)
    ax.axhline(0, color=ps.INK_2, lw=0.6)
    peak = mid.idxmax()
    if mid.max() - mid.min() > 10:
        ax.annotate(f"usually\nhighest", (peak, mid[peak]), xytext=(0, 10), textcoords="offset points", ha="center",
                    fontsize=8, color=ps.INK)
    else:
        ax.text(6.5, 8, "no price season\n(stored grain)", ha="center", fontsize=8, color=ps.INK)
    ax.set_xticks(range(1, 13)); ax.set_xticklabels(months)
    ax.set_title(LABEL[c], fontsize=10)
axes[0].set_ylabel("% above / below the year's average")
fig.suptitle("Each crop has a season when prices climb (line = typical year, band = most years)",
             x=0.01, ha="left", fontsize=12, fontweight="semibold", color=ps.INK)
fig.tight_layout()
ps.save(fig, "09_2_price_seasons")

# %% [markdown]
# ## 3 · Which prices swing the most?

# %%
swing = {}
for c in ["Tomatoes", "Onions", "Potatoes", "Oil (mustard)", "Oil (palm)", "Lentils (masur)", "Wheat flour", "Wheat",
          "Sugar", "Rice"]:
    s = price[c].loc["2012":"2023-07"].dropna()
    swing[c] = 100 * np.log(s).diff().abs().median()
swing = pd.Series(swing).sort_values()
nice = {"Oil (mustard)": "Mustard oil", "Oil (palm)": "Palm oil", "Lentils (masur)": "Masoor dal", "Wheat": "Wheat grain"}
fig, ax = plt.subplots(figsize=(8, 4.2))
colors = [CROP.get(c, ps.BLUE_RAMP[2]) for c in swing.index]
ax.barh([LABEL.get(c, nice.get(c, c)) for c in swing.index], swing.values, color=colors, height=0.65)
for i, v in enumerate(swing.values):
    ax.text(v + 0.2, i, f"{v:.1f}%", va="center", fontsize=9, color=ps.INK_2)
ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
ax.set(xlabel="Typical price change from one month to the next (%)",
       title=f"Tomato prices move ~{swing['Tomatoes'] / swing['Rice']:.0f}× more each month than rice")
footnote(fig, "Median absolute month-to-month change, 2012–Jul 2023. Perishable vegetables cannot be stored, so any "
              "weather hit shows up in price at once.")
ps.save(fig, "09_3_price_swings")

# %% [markdown]
# ## 4 · Heat → electricity demand (North India, daily, 2013–2026)

# %%
north_t = pd.concat({p: S(p, "tmax_c") for p in ["delhi_safdarjung", "wheat_ludhiana", "wheat_hisar", "wheat_meerut",
                                                  "potato_agra"]}, axis=1).mean(axis=1)
e = grid["nr_energy_gwh"]
rel = 100 * (e / e.rolling(365, center=True, min_periods=200).mean() - 1)
d = pd.concat({"t": north_t, "rel": rel}, axis=1).dropna()
summer = d[d.index.month.isin([4, 5, 6])]                       # hot season, before the monsoon
r_sum, p_sum = stats.spearmanr(summer.t, summer.rel)
monsoon = d[d.index.month.isin([7, 8, 9])]
r_mon = stats.spearmanr(monsoon.t, monsoon.rel)[0]
bins = np.arange(np.floor(summer.t.min()), np.ceil(summer.t.max()) + 1, 1.0)
binned = summer.groupby(pd.cut(summer.t, bins)).rel.agg(["mean", "size"])
binned = binned[binned["size"] >= 15]
centers = [iv.mid for iv in binned.index]
hot = summer[summer.t > 35]
slope = np.polyfit(hot.t, hot.rel, 1)[0]
mean_gwh = e.loc["2025"].mean()
results.append({"link": "North India heat → electricity demand (Apr–Jun days)", "r": r_sum, "p": p_sum, "n": len(summer)})

fig, ax = plt.subplots(figsize=(8.5, 4.6))
ax.scatter(summer.t, summer.rel, s=6, color=ps.BLUE_RAMP[2], alpha=0.35, lw=0)
ax.plot(centers, binned["mean"], color=ps.INK, lw=2)
ps.direct_label(ax, centers[-1], binned["mean"].iloc[-1], "average", dx=6)
ax.axhline(0, color=ps.INK_2, lw=0.6)
ax.set(xlabel="Daily maximum temperature, North India (°C)", ylabel="Electricity use vs that year's normal (%)",
       title=f"Every 1 °C above 35 °C adds ~{slope:.1f}% to North India's electricity use (r = {r_sum:.2f})")
footnote(fig, f"Each dot = one hot-season day (Apr–Jun), Northern grid (Delhi, Punjab, Haryana, UP, Rajasthan…). "
              f"{slope:.1f}% of today's ~{mean_gwh:,.0f} GWh/day ≈ {slope / 100 * mean_gwh:.0f} GWh extra per degree per day.\n"
              f"In monsoon months (Jul–Sep) the link is r = {r_mon:.2f}, but humidity and farm pumping for paddy also push "
              f"demand, so those days are shown separately in the thesis.")
ps.save(fig, "09_4_heat_electricity")

# %% [markdown]
# ## 5 · Summer 2024: demand followed the heatwave

# %%
w = slice("2024-04-01", "2024-07-31")
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.5, 5), sharex=True)
a1.plot(north_t.loc[w].index, north_t.loc[w].values, color=ps.SERIES[7])
a1.axhline(40, color=ps.INK_2, lw=0.8, ls=":")
ps.direct_label(a1, north_t.loc[w].index[0], 40, "40 °C", dy=7, dx=0)
a1.set(title="Daily maximum temperature, North India (°C)")
peak = grid["nr_peak_mw"].loc[w] / 1000
a2.plot(peak.index, peak.values, color=ps.SERIES[0])
top = peak.idxmax()
a2.annotate(f"highest: {peak[top]:.0f} GW, {top:%d %b}", (top, peak[top]), xytext=(-8, 8), textcoords="offset points",
            fontsize=9, color=ps.INK, ha="right")
a2.set(title="Evening peak electricity demand, Northern grid (GW)")
a2.xaxis.set_major_locator(mdates.MonthLocator()); a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
fig.suptitle("Summer 2024: demand climbed with the May–June heatwave, and stayed high in the humid monsoon (fans, AC, paddy pumps)",
             x=0.01, ha="left", fontsize=11.5, fontweight="semibold", color=ps.INK)
fig.tight_layout()
ps.save(fig, "09_5_summer_2024")

# %% [markdown]
# ## 6 · Onion: rain at harvest vs price jump (one dot = one year)

# %%
octnov = indices.seasonal(S("onion_nashik", "precip_mm"), "10-01", "11-30", lambda g: g.sum())
onion_jump = change(price["Onions"], 9, 12)
fig, ax = plt.subplots(figsize=(7.5, 4.8))
dd, r, p = year_scatter(ax, octnov, onion_jump, CROP["Onions"], "Rain in Nashik, Oct–Nov (mm)",
                        "Onion price change Sep → Dec (%)", label_years=[2019, 2009, 2010, 2017, 2021, 2023, 2025])
results.append({"link": "Harvest rain (Nashik Oct–Nov) → onion price Sep→Dec", "r": r, "p": p, "n": len(dd)})
r_wo, p_wo = stats.spearmanr(dd.drop(2019).x, dd.drop(2019).y)
ax.set_title(f"More rain at harvest → bigger onion price jump: r = {r:.2f}, {strength(r, p)} ({len(dd)} years)")
footnote(fig, f"Rain in Oct–Nov rots onions in the field and in storage, just as the main crop reaches markets. "
              f"Without the extreme year 2019: r = {r_wo:.2f} (p = {p_wo:.3f}).")
ps.save(fig, "09_6_onion_rain_scatter")

# %% [markdown]
# ## 7 · Tomato: spring heat vs price jump

# %%
tom_t = (S("tomato_kolar", "tmax_c") + S("tomato_madanapalle", "tmax_c")) / 2
spring = indices.seasonal(tom_t, "04-01", "06-15", lambda g: g.mean())
tom_jump = change(price["Tomatoes"], 5, 7)
fig, ax = plt.subplots(figsize=(7.5, 4.8))
both = pd.concat([spring, tom_jump], axis=1).dropna()
extremes = set(both.iloc[:, 1].nlargest(3).index) | {both.iloc[:, 0].idxmax(), both.iloc[:, 0].idxmin()}
dd, r, p = year_scatter(ax, spring, tom_jump, CROP["Tomatoes"], "Average max temperature Apr–mid-Jun, Kolar & Madanapalle (°C)",
                        "Tomato price change May → Jul (%)", label_years=sorted(extremes))
results.append({"link": "Spring heat (tomato belt) → tomato price May→Jul", "r": r, "p": p, "n": len(dd)})
ax.set_title(f"Hotter springs → bigger July tomato jump: r = {r:.2f}, {strength(r, p)} (only {len(dd)} years)")
footnote(fig, "Heat above ~35 °C stops tomato flowers setting fruit. Only 13 years of national tomato prices exist, so this "
              "link is suggestive, not proven.\n2023 was not an unusually hot spring here: its spike also had other reported "
              "causes (less planting after low early-2023 prices, a crop virus, July floods in the north).")
ps.save(fig, "09_7_tomato_heat_scatter")

# %% [markdown]
# ## 8 · Scoreboard: which weather → price links are real?

# %%
belt = pd.concat({p: S(p, "tmax_c") for p in ["wheat_ludhiana", "wheat_hisar", "wheat_meerut", "wheat_indore"]}, axis=1).mean(axis=1)
hot_days = indices.seasonal(belt, "03-01", "04-15", lambda g: indices.exceedance_days(g, 35))
tests = [("Spring heat (wheat belt) → atta price, next 12 months", hot_days, change(price["Wheat flour"], 4, 3, True)),
         ("Spring heat (wheat belt) → wheat grain price, next 12 months", hot_days, change(price["Wheat"], 4, 3, True)),
         ("Monsoon rain (Nashik Jun–Sep) → onion price Jun→Oct",
          indices.seasonal(S("onion_nashik", "precip_mm"), "06-01", "09-30", lambda g: g.sum()), change(price["Onions"], 6, 10)),
         ("Jun–Jul rain (tomato belt) → tomato price May→Aug",
          indices.seasonal((S("tomato_kolar", "precip_mm") + S("tomato_madanapalle", "precip_mm")) / 2, "06-01", "07-31",
                           lambda g: g.sum()), change(price["Tomatoes"], 5, 8)),
         ("Late-winter heat (Agra) → potato price Mar→Oct",
          indices.seasonal(S("potato_agra", "tmax_c"), "02-01", "03-15", lambda g: g.mean()), change(price["Potatoes"], 3, 10))]
for name, x, y in tests:
    d = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
    r, p = stats.spearmanr(d.x, d.y)
    results.append({"link": name, "r": r, "p": p, "n": len(d)})
board = pd.DataFrame(results)
board["verdict"] = [strength(r, p) for r, p in zip(board.r, board.p)]
board = board.sort_values("r")
wio.save(board, "correlation_scoreboard", "results")

fig, ax = plt.subplots(figsize=(10, 4.6))
shade = {"strong link": ps.BLUE_RAMP[5], "moderate link": ps.BLUE_RAMP[3], "possible link": ps.BLUE_RAMP[2],
         "no clear link": GREY_LIGHT}
ax.barh(board["link"], board["r"], color=[shade[v] for v in board["verdict"]], height=0.62)
for i, (r, v, n) in enumerate(zip(board.r, board.verdict, board.n)):
    ax.text(max(r, 0) + 0.02, i, f"r = {r:+.2f}  ·  {v}  ·  {n} {'days' if n > 200 else 'years'}", va="center",
            fontsize=8.5, color=ps.INK_2)
ax.axvline(0, color=ps.INK_2, lw=0.8)
ax.set(xlim=(-0.4, 1.25), xlabel="Rank correlation r (0 = no link, 1 = perfect)")
ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
ax.set_title("Heat drives electricity and harvest rain drives onions; staple grains barely react (government stocks & MSP)")
footnote(fig, "Strong = r ≥ 0.5 and statistically solid (p < 0.05). Possible = r 0.3–0.5 but too few years to be sure.")
ps.save(fig, "09_8_correlation_scoreboard")
board.round(3)
