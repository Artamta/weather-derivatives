# Weather shocks → commodity prices → weather derivatives across the forecast horizon

**New here? Start with [STORY.md](STORY.md): the project in simple pictures (events, contracts, correlations).**

Thesis project (India + global). Three linked questions:

1. **Hazard → price:** how heat, drought/monsoon failure, unseasonal rain and fire move Indian (mandi/retail) and
   world (futures, World Bank) prices — and how much of that runs through policy (export bans).
2. **Derivative design & pricing:** RAINMUMBAI replica (NCDEX, launched May 2026), a wheat grain-filling heat call,
   and a Delhi CDD call; burn analysis vs. daily-model Monte Carlo; basis risk and hedge effectiveness.
3. **Forecast-horizon ladder:** how a contract's fair value and uncertainty evolve as information arrives
   (climatology/ENSO → S2S → medium range → nowcast → realized), and how much each horizon is worth.

## Storage policy (laptop has < 10 GB free)
All gridded data is processed in the cloud — Google Earth Engine (`wxd.gee`), Colab + public Zarr/Icechunk
(`wxd.cloudzarr`), IMD grids on Colab's temp disk — and only small parquet tables land in `data/processed`
(budget 1 GB; `wxd.io.storage_report()` checks it and flags any NetCDF/GRIB that slips in).
**Do not** use Google ARCO-ERA5 for long series: one chunk per hour means ~1 TB of reads for an India series.

## Layout
```
config/      regions (states, stations, forecast boxes), commodities & URLs, contracts, events (weather + policy dates)
src/wxd/     config, io, indices, pricing, horizon, econ, prices, openmeteo, gee, cloudzarr, plotstyle
notebooks/   *.py (source of truth, percent format) -> *.ipynb via tools/py2nb.py; open the .ipynb in Colab
  00_setup_auth                accounts + Earth Engine auth (Colab)
  01_gee_extract_districts     ERA5-Land/IMERG/CHIRPS/FIRMS/MCD64A1/SPEI/SMAP -> district & station tables (Colab)
  02_imd_and_events            IMD gridded rain/Tmax/Tmin -> points/boxes; EM-DAT, IBTrACS (Colab)
  03_prices                    yfinance, World Bank Pink Sheet, FAO FFPI, NOAA RONI/DMI/OMI; CEDA mandi + DCA
  04_hazard_price_eventstudy   export bans -> world futures (runs now); mandi seasonal-baseline paths (needs CEDA)
  05_local_projections         ENSO news -> world food prices (runs now); India state panel (needs GEE + CEDA)
  06_contract_pricing          three anchor contracts: burn vs two-timescale seasonal AR / Markov-gamma
  07_forecast_horizon_ladder   value trajectories + oracle bounds (runs now); real IFS ENS / S2S forecasts (Colab)
tests/       20 unit tests on synthetic data with known answers (pytest)
figures/     paper figures (PNG)
data/        processed/*.parquet only (git-ignored)
```

## HPC / fresh machine setup
```bash
git clone https://github.com/Artamta/weather-derivatives.git
cd weather-derivatives
conda create -n wxd python=3.12 -y && conda activate wxd     # or: module load python; python -m venv .venv
pip install -r requirements.txt                              # analysis (small)
pip install -r requirements-colab.txt                        # + GEE, icechunk/zarr, IMD, CDS for big downloads
python -m pytest -q tests                                    # 20 tests should pass
# Yahoo futures are not stored in git (licence) - re-download (~1 MB):
PYTHONPATH=src python -c "from wxd import prices, io; io.save(prices.yf_close(), 'global_futures_daily', 'prices')"
cd notebooks && python 09_correlations.py                    # any notebook runs as a script; figures -> figures/
```
* `data/processed/` (small tables, see [DATA_SOURCES.md](DATA_SOURCES.md)) comes with the clone.
* Set `WXD_DATA=/path/on/scratch` to write big intermediate files to HPC scratch instead of the repo.
* Many HPCs block internet on compute nodes: run downloads (notebooks 01–03, 07 Part B) on a login/transfer node,
  then submit analysis jobs (`sbatch`) that read only local files.

## Quick start
```bash
pip install -r requirements.txt          # local: light deps only
python -m pytest -q tests                # 20 tests
cd notebooks && python 04_hazard_price_eventstudy.py   # any notebook also runs as a script
python tools/py2nb.py notebooks/*.py     # regenerate .ipynb for Colab
```
Colab: upload the project folder to `MyDrive/weather-derivatives`, open `notebooks/00_setup_auth.ipynb`,
set `GEE_PROJECT`, then 01 → 02 → 03. Cloud-only extras are in `requirements-colab.txt`.

## Accounts needed (free, academic)
Google Earth Engine (noncommercial Cloud project) · Copernicus CDS (SEAS5, ERA5-Drought, UTCI) · ECMWF ECDS
(S2S reforecasts) · CEDA Ashoka (mandi + DCA prices) · EM-DAT · optional NASA FIRMS MAP_KEY.

## Preliminary results (Dec 2026, from data already in `data/processed`)
* **Export bans → world prices:** CBOT/KC wheat +5.0% / +6.2% abnormal over days 0–1 after India's 13 May 2022 ban
  (reaction on Mon 16 May); Thai rice +15.6% vs seasonal baseline the month after the 20 Jul 2023 ban.
  CBOT rough rice is unusable here: its July→Sept roll (14–17 Jul 2023) fakes a −22% "reaction".
* **ENSO news → world food prices:** one-s.d. El Niño surprise → palm oil +4.4% at 12 m, +7.6% at 18 m (India's
  main edible-oil import); soybean oil +4.3% at 18 m; HRW wheat −2.4% at 9–12 m; Thai rice and sugar n.s.
* **Pricing models:** a plain daily AR fitted to the whole year under-states the interannual spread of wheat-belt
  spring Tmax (1.22 vs 1.60 °C) and prices a 2022-type heat season at 0.4% vs 6.5% historically. A monthly slow
  component (with the double-counted daily noise removed) plus a seasonally varying trend matches Delhi CDD
  (s.d. 67 vs 66 historical) and narrows the wheat gap (1.42 °C; 1.7%) — the wheat-belt tail is still too thin,
  so the next step is a season-scale component (e.g. soil-moisture/ENSO state) or block bootstrap.
* **Horizon ladder (oracle bounds, 1991–2026):** for the wheat heat call a perfect 15-day forecast is worth ~0 before
  the season (early-March days rarely exceed 35 °C) but 0.40 CRPS skill 15 days in and 0.99 at 30 days in;
  a perfect 46-day (S2S) forecast is worth 0.46 two weeks before the season. ENSO weighting adds 0.04–0.10 for
  Delhi CDD and *hurts* the wheat call (−0.07). In both 2022 (wheat) and 2024 (Delhi) ENSO pointed the wrong way.
* **Correlations (rank r, same season across years):** North India heat → electricity r = 0.64 (+3.3% demand per °C
  above 35 °C); Nashik harvest rain → onion Sep→Dec price r = 0.52 (26 yrs; 0.46 without 2019); spring heat → tomato
  r = 0.48 (13 yrs, n.s.); heat → wheat grain ~0 (MSP/stocks). Prices: WFP/HDX India retail (no key); power: Grid-India.
* **Basis risk:** ERA5 shows ~70 mm on 26 Jul 2005 at Santacruz, where IMD recorded ~944 mm — station-settled
  rainfall contracts (RAINMUMBAI) need IMD data, not reanalysis.

Interim weather data come from Open-Meteo point series (ERA5-Land temperature; ERA5 rain) and will be replaced by
GEE district / crop-weighted extractions and IMD grids. Dates flagged `verify: true` in `config/events.yaml` must be
checked against IMD/PIB/DGFT before citing.
