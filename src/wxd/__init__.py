"""wxd - weather shocks, commodity prices and weather derivatives across the forecast horizon.

Modules
-------
config     paths and YAML configs (works locally and on Colab via WXD_ROOT / WXD_DATA)
io         parquet helpers + storage guard (raw gridded files never land locally)
indices    weather indices: degree days, exceedance days, SPI, dry spells, rain deviation
pricing    payoffs, burn analysis, seasonal AR (Alaton/Benth CAR) temperature model, rainfall generator
horizon    contract value as information arrives: observed + forecast ensemble + climatology
econ       event studies and panel local projections
prices     no-key price/index fetchers (yfinance, World Bank, FAO, NOAA) and CEDA loaders
gee        Google Earth Engine district/point extraction (needs `earthengine-api`)
cloudzarr  forecast/reanalysis archives on public Zarr/Icechunk stores (needs `icechunk`, `zarr`)
"""

__version__ = "0.1.0"
