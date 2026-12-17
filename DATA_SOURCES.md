# Data sources and attribution

Small processed tables in `data/processed/` are committed so the analysis runs straight after `git clone`.
Licences are as stated by each provider at download time (Dec 2026); check the provider's terms before reuse.

| File(s) | Source | Licence / terms |
|---|---|---|
| `prices/wfp_india_market_monthly`, `prices/wfp_india_national_monthly` | World Food Programme, *India – Food Prices*, via HDX (data.humdata.org); originally Govt. of India DCA price monitoring | CC BY-IGO |
| `prices/pink_sheet_monthly` | World Bank Commodity Price Data (Pink Sheet) | CC BY 4.0 |
| `prices/fao_ffpi_monthly` | FAO Food Price Index | CC BY-NC-SA 3.0 IGO |
| `indices/climate_indices_monthly`, `indices/omi_daily` | NOAA CPC (ONI, Relative ONI), NOAA PSL (DMI, OMI) | US Government work, public domain |
| `weather/points_era5land_daily` | Open-Meteo historical API; contains modified Copernicus Climate Change Service information (ERA5, ERA5-Land) | Open-Meteo data CC BY 4.0; Copernicus licence (attribution) |
| `power/grid_india_daily` | Grid-India (POSOCO) daily power supply reports, parsed by Robbie Andrew (robbieandrew.github.io/india) | see source site; cite Grid-India and R. Andrew |
| `results/*` | Derived results from this project | same as the repository |
| *(not committed)* `prices/global_futures_daily` | Yahoo Finance via `yfinance` | Yahoo terms do not allow redistribution: run `notebooks/03_prices.py` (or the one-liner in README › HPC) |
