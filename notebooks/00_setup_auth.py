# %% [markdown]
# # 00 · Setup (run in Google Colab)
#
# Keep the whole project folder on Google Drive at `MyDrive/weather-derivatives` (upload it once).
# All heavy work (Earth Engine, cloud Zarr, IMD grids) happens in Colab; only small parquet files are
# written to `data/processed`, which you can sync back to the laptop.
#
# **One-time accounts (all free for academic use):**
# 1. Google Earth Engine — register a *noncommercial* Cloud project at https://earthengine.google.com/noncommercial
# 2. Copernicus CDS — https://cds.climate.copernicus.eu (SEAS5 hindcasts, ERA5-Drought SPI/SPEI, UTCI); token in `~/.cdsapirc`
# 3. ECMWF Data Store (ECDS) — https://ecds.ecmwf.int (S2S reforecasts; separate key from CDS)
# 4. CEDA Ashoka — https://agmarknet.ceda.ashoka.edu.in and https://dca.ceda.ashoka.edu.in (mandi + DCA prices)
# 5. EM-DAT — https://public.emdat.be (disaster table, free non-commercial registration)
# 6. Optional: NASA FIRMS MAP_KEY — https://firms.modaps.eosdis.nasa.gov/api/map_key/ (GEE `FIRMS` usually suffices)

# %%
import os, sys
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    os.environ["WXD_ROOT"] = "/content/drive/MyDrive/weather-derivatives"
    %pip install -q earthengine-api icechunk "zarr>=3" gcsfs s3fs xarray statsmodels yfinance openpyxl imdlib cdsapi
ROOT = os.environ.get("WXD_ROOT", os.path.abspath(".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

# %%
from wxd import config, io as wio
print(config.ROOT, config.DATA_DIR)
print(wio.storage_report())

# %% [markdown]
# ## Earth Engine authentication
# Replace `YOUR_CLOUD_PROJECT` with the project ID you registered for noncommercial Earth Engine use.

# %%
GEE_PROJECT = "YOUR_CLOUD_PROJECT"
from wxd import gee
gee.init(GEE_PROJECT)
states = gee.list_admin1()
print(len(states), "GAUL admin-1 names, e.g.", states[:8])
missing = [s for s in config.regions()["daily_states"] if config.gaul_name(s) not in states]
print("States in config not found in GAUL (fix gaul_aliases in config/regions.yaml):", missing)

# %% [markdown]
# ## CDS / ECDS keys (only needed for SEAS5, ERA5-Drought and S2S reforecasts)
# New-format `~/.cdsapirc` (personal access token, no `UID:` prefix):
# ```
# url: https://cds.climate.copernicus.eu/api
# key: <your-token>
# ```
