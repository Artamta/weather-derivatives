# %% [markdown]
# # 02 · IMD gridded data + ready-made event layers (Colab)
#
# IMD 0.25° rainfall (~25 MB/year) and 1° Tmax/Tmin are downloaded to **Colab's temporary disk**
# (`/content/imd_tmp`), reduced to station points, forecast boxes and an all-India land mean, then deleted.
# Only small parquet files reach Drive. IMD is the ground truth for RAINMUMBAI-style station settlement:
# ERA5 badly underestimates Mumbai extremes (26 Jul 2005: ~944 mm at Santacruz vs ~70 mm in ERA5).

# %%
import os, sys, shutil
if "google.colab" in sys.modules:
    from google.colab import drive; drive.mount("/content/drive")
    os.environ["WXD_ROOT"] = "/content/drive/MyDrive/weather-derivatives"
    import subprocess; subprocess.run([sys.executable, "-m", "pip", "install", "-q", "imdlib"], check=True)
sys.path.insert(0, os.path.join(os.environ.get("WXD_ROOT", os.path.abspath("..")), "src"))
import numpy as np, pandas as pd, xarray as xr
from wxd import config, io as wio, cloudzarr

TMP = "/content/imd_tmp" if "google.colab" in sys.modules else os.path.expanduser("~/imd_tmp_DELETE_ME")
YEARS = (1981, 2025)

# %%
import imdlib

def imd_reduce(var: str, years=YEARS) -> pd.DataFrame:
    """Download one IMD variable year by year, reduce, delete raw. Returns long [where, date, value]."""
    reg = config.regions()
    out = []
    for y in range(years[0], years[1] + 1):
        d = imdlib.get_data(var, y, y, fn_format="yearwise", file_dir=TMP)
        ds = d.get_xarray()
        da = ds[var].where(ds[var] > -900)
        for name, p in reg["points"].items():
            v = da.sel(lat=p["lat"], lon=p["lon"], method="nearest").to_series()
            out.append(pd.DataFrame({"where": name, "date": v.index, "value": v.values}))
        for name, box in reg["forecast_boxes"].items():
            sub = da.sel(lat=slice(box["lat_min"], box["lat_max"]), lon=slice(box["lon_min"], box["lon_max"]))
            v = sub.weighted(np.cos(np.deg2rad(sub.lat))).mean(["lat", "lon"]).to_series()
            out.append(pd.DataFrame({"where": f"box_{name}", "date": v.index, "value": v.values}))
        shutil.rmtree(TMP, ignore_errors=True)               # keep the disk clean every year
    df = pd.concat(out, ignore_index=True)
    df["var"] = var
    return df

imd = pd.concat([imd_reduce("rain"), imd_reduce("tmax"), imd_reduce("tmin")], ignore_index=True)
imd = imd.pivot_table(index=["where", "date"], columns="var", values="value").reset_index()
imd = imd.rename(columns={"rain": "precip_mm", "tmax": "tmax_c", "tmin": "tmin_c"})
print(wio.save(imd, "imd_points_boxes_daily", "weather"))

# %% [markdown]
# ### Sanity checks against known IMD facts

# %%
ai = imd[imd["where"] == "box_all_india"].set_index("date")["precip_mm"]
jjas = ai[ai.index.month.isin([6, 7, 8, 9])].groupby(ai[ai.index.month.isin([6, 7, 8, 9])].index.year).sum()
dev = 100 * (jjas / jjas.loc[1991:2020].mean() - 1)
print(dev.loc[[2002, 2009, 2014, 2015, 2023]].round(1))   # expect roughly -19, -22, -12, -14, -6 (box mean != IMD all-India)
aug = ai[ai.index.month == 8].groupby(ai[ai.index.month == 8].index.year).sum()
print("Aug 2023 vs 1991-2020:", round(100 * (aug.loc[2023] / aug.loc[1991:2020].mean() - 1), 1), "%")

# %% [markdown]
# ## Ready-made event layers (small downloads, see config/events.yaml for the curated catalogue)
#
# * **EM-DAT**: log in at https://public.emdat.be, export the public table (xlsx), upload to `data/external/` then run below.
# * **ERA5-Drought SPI/SPEI** (CDS `derived-drought-historical-monthly`) — pull only the India box, 1–12 month SPEI.
# * **IBTrACS** NI basin CSV — cyclone tracks near India.

# %%
emdat_path = config.DATA_DIR / "external" / "emdat_public.xlsx"
if emdat_path.exists():
    em = pd.read_excel(emdat_path)
    em = em[em["Country"].eq("India")]
    keep = [c for c in ["DisNo.", "Disaster Type", "Disaster Subtype", "Event Name", "Location", "Start Year",
                        "Start Month", "Start Day", "End Year", "End Month", "End Day", "Total Deaths",
                        "Total Affected", "Total Damage, Adjusted ('000 US$)"] if c in em.columns]
    print(wio.save(em[keep], "emdat_india", "events"))

# %%
import io as _io, requests
url = "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.NI.list.v04r01.csv"
ib = pd.read_csv(_io.BytesIO(requests.get(url, timeout=300).content), skiprows=[1], low_memory=False,
                 usecols=["SID", "SEASON", "NAME", "ISO_TIME", "LAT", "LON", "USA_WIND", "DIST2LAND", "LANDFALL"])
ib["ISO_TIME"] = pd.to_datetime(ib["ISO_TIME"])
ib = ib[ib["SEASON"] >= 1981]
print(wio.save(ib, "ibtracs_north_indian", "events"))
