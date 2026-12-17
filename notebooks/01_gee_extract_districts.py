# %% [markdown]
# # 01 · Earth Engine: gridded data → district and station means (Colab)
#
# Each export = one source × one year: all daily images stacked with `toBands()`, one `reduceRegions`
# over the districts, CSV to Drive (`MyDrive/wxd_gee/`, ~1–2 MB each). Nothing gridded is downloaded.
#
# | Export | Regions | Years | Approx. size |
# |---|---|---|---|
# | ERA5-Land daily (tmax, tmin, tmean, precip, dewpoint, soil water) | districts in `daily_states` | 1981–2026 | ~60 MB CSV → ~40 MB parquet |
# | ERA5-Land + IMERG daily | station points (Mumbai, Delhi, wheat proxies) | 1981/2000–2026 | < 5 MB |
# | FIRMS fire pixel-days, MCD64A1 burned km², SPEI 1/3/6, TerraClimate PDSI, SMAP | all-India districts, monthly | 2001–2026 | < 20 MB |

# %%
import os, sys
if "google.colab" in sys.modules:
    from google.colab import drive; drive.mount("/content/drive")
    os.environ["WXD_ROOT"] = "/content/drive/MyDrive/weather-derivatives"
    %pip install -q earthengine-api
sys.path.insert(0, os.path.join(os.environ.get("WXD_ROOT", ".."), "src"))
from wxd import config, gee
GEE_PROJECT = "YOUR_CLOUD_PROJECT"
gee.init(GEE_PROJECT)
YEAR_NOW = 2026

# %%
reg = config.regions()
districts_daily = gee.admin2(reg["daily_states"])
districts_all = gee.admin2()
stations = gee.points()
print("daily districts:", districts_daily.size().getInfo(), "| all districts:", districts_all.size().getInfo())

# %% [markdown]
# ### Sanity check before launching ~100 tasks: one point, one month, interactive

# %%
chk = gee.point_series(28.5844, 77.2058, "2022-03-01", "2022-04-01", "era5land")
chk[["tmax_c", "tmin_c", "precip_mm"]].describe().round(1)   # expect Delhi Mar-2022 tmax ~ 33-40 C

# %% [markdown]
# ### Launch exports (they run on Google's servers; check progress in the cell below or at code.earthengine.google.com/tasks)

# %%
tasks = []
tasks += gee.export_years("era5land", range(1981, YEAR_NOW + 1), districts_daily, tag="dist")
tasks += gee.export_years("era5land", range(1981, YEAR_NOW + 1), stations, tag="pts", scale=2000)
tasks += gee.export_years("imerg", range(2001, YEAR_NOW + 1), stations, tag="pts", scale=2000)
for src in ["fire", "burned", "spei", "terraclimate"]:
    tasks += gee.export_years(src, range(2001, YEAR_NOW + 1), districts_all, tag="dist")
tasks += gee.export_years("smap", range(2015, YEAR_NOW + 1), districts_all, tag="dist")
len(tasks)

# %%
st = gee.task_status(300)
st["state"].value_counts(), st[st.state == "FAILED"].head()

# %% [markdown]
# ### When all tasks are COMPLETED: Drive CSVs → tidy parquet in `data/processed/weather`

# %%
from wxd import io as wio
FOLDER = "/content/drive/MyDrive/wxd_gee"
for src, tag in [("era5land", "dist"), ("era5land", "pts"), ("imerg", "pts"), ("fire", "dist"),
                 ("burned", "dist"), ("spei", "dist"), ("terraclimate", "dist"), ("smap", "dist")]:
    try:
        print(gee.collect_exports(FOLDER, src, tag, out_name=f"weather/{src}_{tag}"))
    except FileNotFoundError as e:
        print("skip:", e)
wio.storage_report()
