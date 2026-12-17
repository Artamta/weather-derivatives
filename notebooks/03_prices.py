# %% [markdown]
# # 03 · Prices: global (no key) + India (CEDA, Ashoka)
#
# Global series are fetched in memory and saved as parquet (~1 MB total). Indian mandi/retail prices come from
# CEDA's portals (Ashoka): download CSVs for the commodities in `config/commodities.yaml` into
# `data/external/ceda/` (filter by commodity before downloading to keep files small), then run the India cells.
#
# Note: SEBI has suspended NCDEX soybean, chana, wheat, paddy, CPO, moong and mustard futures since 2021
# (extended to 31 Mar 2027), so those commodities use mandi/spot prices.

# %%
import os, sys
if "google.colab" in sys.modules:
    from google.colab import drive; drive.mount("/content/drive")
    os.environ["WXD_ROOT"] = "/content/drive/MyDrive/weather-derivatives"
sys.path.insert(0, os.path.join(os.environ.get("WXD_ROOT", os.path.abspath("..")), "src"))
import pandas as pd
from wxd import config, io as wio, prices

# %%
fut = prices.yf_close(start="2000-01-01")
print(fut.notna().sum())
wio.save(fut, "global_futures_daily", "prices")
for name in ["wheat_cbot", "rough_rice", "sugar_11"]:
    print(name, "roll-jump candidates:", len(prices.roll_jumps(fut[name].dropna())))

# %%
wio.save(prices.pink_sheet(), "pink_sheet_monthly", "prices")
wio.save(prices.fao_ffpi(), "fao_ffpi_monthly", "prices")
clim = pd.concat({"roni": prices.oni(relative=True), "oni": prices.oni(relative=False), "dmi": prices.dmi()}, axis=1)
clim.index.name = "date"
wio.save(clim, "climate_indices_monthly", "indices")
wio.save(prices.omi(), "omi_daily", "indices")

# %% [markdown]
# ## India: CEDA Agri Market Data (mandi) and CEDA DCA daily food prices

# %%
ceda_dir = config.DATA_DIR / "external" / "ceda"
agm_files = sorted(ceda_dir.glob("agmarknet_*.csv"))
dca_files = sorted(ceda_dir.glob("dca_*.csv"))
print(len(agm_files), "agmarknet files;", len(dca_files), "DCA files")

# %%
if agm_files:
    agm = prices.load_ceda(agm_files, config.commodities()["india"]["ceda_agmarknet"]["commodities"])
    print(agm.columns.tolist(), agm["date"].min(), agm["date"].max())
    # state-level daily modal price (arrival-weighted) - the panel used for local projections
    by_state = (agm.dropna(subset=["modal_price"])
                   .assign(w=lambda d: d.get("arrivals", 1).fillna(0) + 1e-9)
                   .groupby(["commodity", "state", "date"])
                   .apply(lambda g: (g["modal_price"] * g["w"]).sum() / g["w"].sum())
                   .rename("modal_price").reset_index())
    wio.save(by_state, "mandi_state_daily", "prices")
    wio.save(prices.national_series(agm), "mandi_national_daily", "prices")

# %%
if dca_files:
    dca = prices.load_ceda(dca_files, config.commodities()["india"]["ceda_dca"]["commodities"])
    wio.save(dca, "dca_centre_daily", "prices")
    wio.save(prices.national_series(dca, value="price", weight=None), "dca_national_daily", "prices")

# %%
wio.storage_report()
