"""Forecast and reanalysis archives on public cloud Zarr / Icechunk stores (run in Colab).

Reads are lazy: only the chunks covering a small box are fetched, reduced to a cos-latitude weighted
box mean, aggregated to daily values per (init_time, lead_day, member), and saved as a small parquet.

Store paths verified Dec 2026 from dynamical.org's STAC catalog, AWS open-data registry and the
WeatherBench2 data guide; bucket regions marked `verify` were not confirmed - if `open_store` fails
with a region/permission error, check https://dynamical.org or the AWS registry entry.
Install in Colab:  pip install icechunk "zarr>=3" xarray gcsfs
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

STORES = {
    # ---- medium range (1-15 d) and extended range
    "ifs_ens_15d": dict(kind="icechunk", bucket="dynamical-ecmwf-ifs-ens",
                        prefix="ecmwf-ifs-ens-forecast-15-day-0-25-degree/v0.1.0.icechunk/", region="us-west-2"),  # verify region
    "gefs_35d": dict(kind="icechunk", bucket="dynamical-noaa-gefs",
                     prefix="noaa-gefs-forecast-35-day/v0.2.0.icechunk/", region="us-west-2"),                     # verify region
    "gfs": dict(kind="icechunk", bucket="dynamical-noaa-gfs",
                prefix="noaa-gfs-forecast/v0.2.7.icechunk/", region="us-west-2"),                                 # verify region
    # ---- sub-seasonal (weeks 2-6)
    "ifs_subs_46d": dict(kind="icechunk", bucket="dynamical-ecmwf-ifs-subs",
                         prefix="ecmwf-ifs-subs-forecast-46-day-daily-1-5-degree/v0.1.0.icechunk/", region="us-west-2"),  # verify
    "planette_s2s_reforecast": dict(kind="icechunk", bucket="planette-ifs-46-day", prefix="reforecasts",
                                    region="us-east-2"),
    # ---- nowcast / near-real-time precipitation
    "imerg_late": dict(kind="icechunk", bucket="dynamical-nasa-imerg",
                       prefix="nasa-imerg-analysis-late/v0.1.0.icechunk/", region="us-west-2"),
    "imerg_early": dict(kind="icechunk", bucket="dynamical-nasa-imerg",
                        prefix="nasa-imerg-analysis-early/v0.1.0.icechunk/", region="us-west-2"),
    # ---- reanalysis, time-series chunked (use instead of Google ARCO-ERA5 for long series)
    "era5_earthmover": dict(kind="icechunk", bucket="earthmover-icechunk-era5", prefix="icechunkV2",
                            region="us-east-1", group="single/temporal"),
    # ---- WeatherBench2 archived forecasts (static, 2016-2022)
    "wb2_hres": dict(kind="zarr", url="gs://weatherbench2/datasets/hres/2016-2022-0012-1440x721.zarr"),
    "wb2_ifs_ens": dict(kind="zarr", url="gs://weatherbench2/datasets/ifs_ens/2018-2022-1440x721.zarr"),
}


def open_store(name_or_spec, **open_kw):
    """Open a store from STORES (or a spec dict) as a lazy xarray Dataset."""
    import xarray as xr

    spec = STORES[name_or_spec] if isinstance(name_or_spec, str) else name_or_spec
    kw = {"chunks": None, **open_kw}
    if spec["kind"] == "icechunk":
        import icechunk

        storage = icechunk.s3_storage(bucket=spec["bucket"], prefix=spec["prefix"], region=spec["region"],
                                      anonymous=True)
        repo = icechunk.Repository.open(storage)
        session = repo.readonly_session(spec.get("branch", "main"))
        return xr.open_zarr(session.store, group=spec.get("group"), consolidated=False, **kw)
    if spec["kind"] == "zarr":
        return xr.open_zarr(spec["url"], storage_options={"token": "anon"}, **kw)
    raise ValueError(spec["kind"])


def describe(ds) -> pd.DataFrame:
    """One row per data variable: dims, shape, chunking, units - check before extracting."""
    rows = []
    for v, da in ds.data_vars.items():
        enc = da.encoding.get("chunks") or da.encoding.get("preferred_chunks")
        rows.append({"var": v, "dims": da.dims, "shape": da.shape, "chunks": enc,
                     "units": da.attrs.get("units"), "long_name": da.attrs.get("long_name")})
    return pd.DataFrame(rows).set_index("var")


def _coord(ds, *names):
    return next(n for n in names if n in ds.coords or n in ds.dims)


def subset_box(ds, box: dict):
    """Select lat/lon box, handling 0-360 longitudes and descending latitudes."""
    lat, lon = _coord(ds, "latitude", "lat"), _coord(ds, "longitude", "lon")
    lo0, lo1 = box["lon_min"], box["lon_max"]
    if float(ds[lon].max()) > 180:
        lo0, lo1 = lo0 % 360, lo1 % 360
    lats = ds[lat].values
    la = slice(box["lat_max"], box["lat_min"]) if lats[0] > lats[-1] else slice(box["lat_min"], box["lat_max"])
    sub = ds.sel({lat: la, lon: slice(lo0, lo1)})
    if sub.sizes[lat] == 0 or sub.sizes[lon] == 0:          # box smaller than grid spacing -> nearest point
        c = {lat: (box["lat_min"] + box["lat_max"]) / 2, lon: ((lo0 + lo1) / 2)}
        sub = ds.sel(c, method="nearest").expand_dims([lat, lon])
    return sub


def box_mean(da, box: dict):
    lat, lon = _coord(da, "latitude", "lat"), _coord(da, "longitude", "lon")
    sub = subset_box(da, box)
    w = np.cos(np.deg2rad(sub[lat]))
    return sub.weighted(w).mean([lat, lon])


def daily_forecast_table(da, box: dict, init_times: Iterable, how: str = "mean", scale: float = 1.0,
                         offset: float = 0.0, tz_offset_hours: float = 5.5) -> pd.DataFrame:
    """Box-mean forecast -> daily values per member.

    Returns long DataFrame [init_time, valid_date, lead_day, member, value]. `how` = mean | max | min | sum
    over the lead times falling on each local (IST by default) calendar day; value*scale + offset converts
    units (e.g. K -> C: offset=-273.15; precipitation rate kg m-2 s-1 -> mm/day: scale=86400 with how='mean').
    """
    init = _coord(da, "init_time", "time")
    lead = _coord(da, "lead_time", "prediction_timedelta", "step")
    member = next((d for d in ("ensemble_member", "number", "member", "realization") if d in da.dims), None)
    out = []
    for t in pd.DatetimeIndex(list(init_times)):
        x = box_mean(da.sel({init: t}), box).load()
        df = x.to_dataframe(name="value").reset_index()
        df["valid"] = t + pd.to_timedelta(df[lead]) + pd.Timedelta(hours=tz_offset_hours)
        df["valid_date"] = df["valid"].dt.normalize()
        keys = ["valid_date"] + ([member] if member else [])
        g = getattr(df.groupby(keys)["value"], how)().reset_index()
        g["value"] = g["value"] * scale + offset
        g["init_time"] = t
        g["lead_day"] = (g["valid_date"] - t.normalize()).dt.days
        out.append(g.rename(columns={member: "member"} if member else {}))
    res = pd.concat(out, ignore_index=True)
    if "member" not in res:
        res["member"] = 0
    return res[["init_time", "valid_date", "lead_day", "member", "value"]]


def as_ensemble_frame(table: pd.DataFrame, init_time) -> pd.DataFrame:
    """One forecast run -> DataFrame indexed by valid date, columns = members (input for wxd.horizon)."""
    t = table[table["init_time"] == pd.Timestamp(init_time)]
    return t.pivot_table(index="valid_date", columns="member", values="value")
