"""Open-Meteo historical archive (ERA5 / ERA5-Land, no key) for station-point daily series.

A zero-setup fallback for point contracts (Mumbai rain, Delhi CDD) while GEE access is being set up,
and a cross-check on GEE extractions. Open-Meteo's `era5_land` model has NO precipitation, so
`points_daily` takes temperatures from ERA5-Land (~9 km) and precipitation from ERA5 (0.25 deg). Free for non-commercial use (~10k calls/day); point values are
the nearest grid cell, not area means - use GEE (`wxd.gee`) for district/crop-weighted indices.
"""
from __future__ import annotations

import time

import pandas as pd
import requests

from . import config

URL = "https://archive-api.open-meteo.com/v1/archive"
TEMP = {"temperature_2m_max": "tmax_c", "temperature_2m_min": "tmin_c", "temperature_2m_mean": "tmean_c"}
PRECIP = {"precipitation_sum": "precip_mm"}
DAILY = {**TEMP, **PRECIP}


def daily(lat: float, lon: float, start: str, end: str, model: str = "era5_land",
          variables: dict[str, str] | None = None, tz: str = "Asia/Kolkata") -> pd.DataFrame:
    variables = variables or DAILY
    params = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
              "daily": ",".join(variables), "models": model, "timezone": tz}
    for attempt in range(6):                       # long requests count as many calls -> back off on 429
        r = requests.get(URL, params=params, timeout=180)
        if r.status_code != 429:
            break
        time.sleep(int(r.headers.get("Retry-After", 0)) or 30 * (attempt + 1))
    r.raise_for_status()
    js = r.json()
    df = pd.DataFrame(js["daily"]).rename(columns=variables)
    df.index = pd.to_datetime(df.pop("time"))
    df.index.name = "date"
    df.attrs.update(grid_lat=js.get("latitude"), grid_lon=js.get("longitude"), model=model)
    return df


def points_daily(names: list[str] | None = None, start: str = "1981-01-01", end: str | None = None,
                 temp_model: str = "era5_land", precip_model: str = "era5", pause_s: float = 20.0) -> pd.DataFrame:
    """Daily series for config/regions.yaml points -> long DataFrame [point, date, tmax_c, ..., precip_mm]."""
    end = end or (pd.Timestamp.today().normalize() - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    pts = config.regions()["points"]
    out = []
    for n, p in pts.items():
        if names and n not in names:
            continue
        t = daily(p["lat"], p["lon"], start, end, temp_model, TEMP)
        time.sleep(pause_s)
        r = daily(p["lat"], p["lon"], start, end, precip_model, PRECIP)
        d = t.join(r).reset_index()
        d.insert(0, "point", n)
        out.append(d)
        time.sleep(pause_s)
    return pd.concat(out, ignore_index=True)
