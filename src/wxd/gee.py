"""Google Earth Engine extraction: gridded data -> district / station means, computed server-side.

Pattern: for one year, stack all daily (or monthly) images into one multi-band image with `toBands()`,
run a single `reduceRegions` over the districts, and export a wide CSV to Google Drive (one row per
district, ~1-2 MB). `collect_exports` (run in Colab with Drive mounted) turns those CSVs into a tidy
parquet table. No gridded data is ever downloaded.

Band names carry a `_dYYYYMMDD` tag so dates survive `toBands()` regardless of system:index handling.
"""
from __future__ import annotations

import glob
from pathlib import Path
from typing import Callable

import pandas as pd

from . import config, io as wio

try:
    import ee
except ImportError:  # pragma: no cover - only needed where GEE is used
    ee = None

ERA5L = "ECMWF/ERA5_LAND/DAILY_AGGR"
ERA5L_BANDS = {                      # GEE band -> (project name, scale, offset): value*scale + offset
    "temperature_2m_max": ("tmax_c", 1.0, -273.15),
    "temperature_2m_min": ("tmin_c", 1.0, -273.15),
    "temperature_2m": ("tmean_c", 1.0, -273.15),
    "dewpoint_temperature_2m": ("dewpoint_c", 1.0, -273.15),
    "total_precipitation_sum": ("precip_mm", 1000.0, 0.0),
    "volumetric_soil_water_layer_1": ("swvl1", 1.0, 0.0),
}
IMERG = "NASA/GPM_L3/IMERG_V07"
CHIRPS_V2 = "UCSB-CHG/CHIRPS/DAILY"
FIRMS = "FIRMS"
MCD64A1 = "MODIS/061/MCD64A1"
SPEI = "CSIC/SPEI/2_11"
TERRACLIMATE = "IDAHO_EPSCOR/TERRACLIMATE"
SMAP = "NASA/SMAP/SPL4SMGP/008"
ID_COLS = ["ADM1_NAME", "ADM2_NAME", "ADM2_CODE"]


# --------------------------------------------------------------------------- setup & regions
def init(project: str | None = None) -> None:
    """Authenticate (first time opens a browser/Colab prompt) and initialise with your Cloud project."""
    try:
        ee.Initialize(project=project)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project)


def admin2(states: list[str] | None = None) -> "ee.FeatureCollection":
    b = config.regions()["boundaries"]
    fc = ee.FeatureCollection(b["collection"]).filter(ee.Filter.eq("ADM0_NAME", b["country"]))
    if states:
        fc = fc.filter(ee.Filter.inList(b["admin1_field"], [config.gaul_name(s) for s in states]))
    return fc


def list_admin1() -> list[str]:
    return sorted(admin2().aggregate_array(config.regions()["boundaries"]["admin1_field"]).distinct().getInfo())


def points(names: list[str] | None = None, buffer_m: float | None = None) -> "ee.FeatureCollection":
    """Station points from config/regions.yaml as buffered features (properties ADM1_NAME='point',
    ADM2_NAME=<name>, ADM2_CODE=-i so they share the district schema)."""
    r = config.regions()
    pts = r["points"]
    buffer_m = buffer_m or r.get("point_buffer_m", 5000)
    feats = [ee.Feature(ee.Geometry.Point([p["lon"], p["lat"]]).buffer(buffer_m),
                        {"ADM1_NAME": "point", "ADM2_NAME": n, "ADM2_CODE": -(i + 1)})
             for i, (n, p) in enumerate(pts.items()) if names is None or n in names]
    return ee.FeatureCollection(feats)


def list_bands(collection_id: str) -> list[str]:
    return ee.ImageCollection(collection_id).first().bandNames().getInfo()


# --------------------------------------------------------------------------- collections with tagged bands
def _tag(img: "ee.Image", names: list[str], tag: bool = True, fmt: str = "YYYYMMdd") -> "ee.Image":
    """Rename bands to `<name>_dYYYYMMDD` (tag=True, for toBands exports) or plain `<name>`."""
    if not tag:
        return img.rename(names)
    d = ee.Date(img.get("system:time_start")).format(fmt)
    return img.rename([ee.String(n).cat("_d").cat(d) for n in names])


def _reduce_or_masked(col: "ee.ImageCollection", reduce: Callable, bands: list[str]) -> "ee.Image":
    """reduce(col) if the collection is non-empty, else a fully masked image with `bands` (-> NaN)."""
    empty = ee.Image.constant([0] * len(bands)).rename(bands).updateMask(0)
    return ee.Image(ee.Algorithms.If(col.size().gt(0), reduce(col), empty))


def era5land_daily(start: str, end: str, tag: bool = True, bands: dict | None = None) -> "ee.ImageCollection":
    bands = bands or ERA5L_BANDS
    src, (names, scales, offsets) = list(bands), zip(*bands.values())
    names, scales, offsets = list(names), list(scales), list(offsets)

    def conv(img):
        out = img.select(src).multiply(ee.Image.constant(scales)).add(ee.Image.constant(offsets))
        return _tag(out.set("system:time_start", img.get("system:time_start")), names, tag)

    return ee.ImageCollection(ERA5L).filterDate(start, end).map(conv)


def imerg_daily(start: str, end: str, tag: bool = True) -> "ee.ImageCollection":
    """Daily precipitation (mm/day) from half-hourly IMERG V07 (mean rate x 24)."""
    col = ee.ImageCollection(IMERG).select("precipitation")
    s = ee.Date(start)
    n = ee.Date(end).difference(s, "day")

    def day(k):
        d0 = s.advance(k, "day")
        img = _reduce_or_masked(col.filterDate(d0, d0.advance(1, "day")), lambda c: c.mean().multiply(24),
                                ["precipitation"])
        return _tag(img.set("system:time_start", d0.millis()), ["precip_mm"], tag)

    return ee.ImageCollection(ee.List.sequence(0, n.subtract(1)).map(day))


def chirps_daily(start: str, end: str, tag: bool = True, collection: str = CHIRPS_V2,
                 band: str = "precipitation") -> "ee.ImageCollection":
    return ee.ImageCollection(collection).filterDate(start, end).select(band).map(lambda i: _tag(i, ["precip_mm"], tag))


def _monthly(start: str, end: str, make: Callable[["ee.Date"], "ee.Image"], names: list[str],
             tag: bool = True) -> "ee.ImageCollection":
    s = ee.Date(start)
    n = ee.Date(end).difference(s, "month").round()

    def month(k):
        m0 = s.advance(k, "month")
        return _tag(make(m0).set("system:time_start", m0.millis()), names, tag)

    return ee.ImageCollection(ee.List.sequence(0, n.subtract(1)).map(month))


def fire_monthly(start: str, end: str, tag: bool = True, min_confidence: int = 50) -> "ee.ImageCollection":
    """FIRMS fire pixel-days per 1 km pixel per month (sum over a district = fire pixel-day count)."""
    col = ee.ImageCollection(FIRMS)

    def make(m0):
        c = col.filterDate(m0, m0.advance(1, "month")).map(
            lambda i: i.select("T21").updateMask(i.select("confidence").gte(min_confidence)))
        return _reduce_or_masked(c, lambda x: x.count().unmask(0), ["T21"])

    return _monthly(start, end, make, ["fire_px"], tag)


def burned_monthly(start: str, end: str, tag: bool = True) -> "ee.ImageCollection":
    """MCD64A1 burned area in km2 per pixel (sum over a district = burned km2)."""
    col = ee.ImageCollection(MCD64A1).select("BurnDate")

    def make(m0):
        return _reduce_or_masked(col.filterDate(m0, m0.advance(1, "month")),
                                 lambda c: c.max().gt(0).unmask(0).multiply(ee.Image.pixelArea()).divide(1e6),
                                 ["BurnDate"])

    return _monthly(start, end, make, ["burned_km2"], tag)


def spei_monthly(start: str, end: str, tag: bool = True, scales=(1, 3, 6)) -> "ee.ImageCollection":
    src = [f"SPEI_{s:02d}_month" for s in scales]
    names = [f"spei{s}" for s in scales]
    return ee.ImageCollection(SPEI).filterDate(start, end).select(src).map(lambda i: _tag(i, names, tag))


def terraclimate_monthly(start: str, end: str, tag: bool = True) -> "ee.ImageCollection":
    return ee.ImageCollection(TERRACLIMATE).filterDate(start, end).select(["pdsi", "soil"]).map(
        lambda i: _tag(i.multiply(ee.Image.constant([0.01, 0.1])).set("system:time_start", i.get("system:time_start")),
                       ["pdsi", "soil_mm"], tag))


def smap_monthly(start: str, end: str, tag: bool = True) -> "ee.ImageCollection":
    bands = ["sm_surface", "sm_rootzone"]
    col = ee.ImageCollection(SMAP).select(bands)
    return _monthly(start, end, lambda m0: _reduce_or_masked(col.filterDate(m0, m0.advance(1, "month")),
                                                             lambda c: c.mean(), bands), bands, tag)


SOURCES: dict[str, tuple[Callable, str, int]] = {   # name -> (collection builder, reducer, scale m)
    "era5land": (era5land_daily, "mean", 5000),
    "imerg": (imerg_daily, "mean", 5000),
    "chirps": (chirps_daily, "mean", 5000),
    "fire": (fire_monthly, "sum", 1000),
    "burned": (burned_monthly, "sum", 500),
    "spei": (spei_monthly, "mean", 10000),
    "terraclimate": (terraclimate_monthly, "mean", 5000),
    "smap": (smap_monthly, "mean", 9000),
}


# --------------------------------------------------------------------------- exports
def export_year(source: str, year: int, fc: "ee.FeatureCollection", tag: str, folder: str = "wxd_gee",
                scale: int | None = None, start: str | None = None, end: str | None = None, **kw) -> "ee.batch.Task":
    """Start a Drive export of `source` for one calendar year over `fc`. File: <folder>/<source>_<tag>_<year>.csv"""
    build, reducer, default_scale = SOURCES[source]
    col = build(start or f"{year}-01-01", end or f"{year + 1}-01-01", **kw)
    red = {"mean": ee.Reducer.mean(), "sum": ee.Reducer.sum()}[reducer]
    table = col.toBands().reduceRegions(collection=fc, reducer=red, scale=scale or default_scale, tileScale=4)
    table = table.map(lambda f: ee.Feature(None, f.toDictionary()))
    name = f"{source}_{tag}_{year}"
    task = ee.batch.Export.table.toDrive(collection=table, description=name, folder=folder,
                                         fileNamePrefix=name, fileFormat="CSV")
    task.start()
    return task


def export_years(source: str, years, fc, tag: str, **kw) -> list:
    return [export_year(source, y, fc, tag, **kw) for y in years]


def task_status(limit: int = 50) -> pd.DataFrame:
    rows = [{"name": t.config.get("description"), "state": t.status().get("state"),
             "error": t.status().get("error_message")} for t in ee.batch.Task.list()[:limit]]
    return pd.DataFrame(rows)


def point_series(lat: float, lon: float, start: str, end: str, source: str = "era5land", scale: int = 5000) -> pd.DataFrame:
    """Small interactive pull (no export) for quick looks: values at one point, one row per image date."""
    col = SOURCES[source][0](start, end, tag=False)
    info = col.getRegion(ee.Geometry.Point([lon, lat]), scale).getInfo()
    df = pd.DataFrame(info[1:], columns=info[0])
    df["date"] = pd.to_datetime(df["time"], unit="ms").dt.normalize()
    return df.drop(columns=["id", "longitude", "latitude", "time"]).groupby("date").mean()


# --------------------------------------------------------------------------- Drive CSVs -> parquet (Colab)
def collect_exports(folder: str | Path, source: str, tag: str, id_cols: list[str] = ID_COLS,
                    out_name: str | None = None) -> Path:
    """Read all `<source>_<tag>_<year>.csv` in a mounted Drive folder, reshape to long-then-wide
    (one column per band), and save data/processed/<out_name>.parquet."""
    files = sorted(glob.glob(str(Path(folder) / f"{source}_{tag}_*.csv")))
    if not files:
        raise FileNotFoundError(f"no exports matching {source}_{tag}_*.csv in {folder}")
    parts = []
    for f in files:
        wide = pd.read_csv(f)
        keep = [c for c in id_cols if c in wide.columns]
        parts.append(wio.wide_gee_to_long(wide, keep))
    long = pd.concat(parts, ignore_index=True)
    keys = [c for c in id_cols if c in long.columns] + ["date"]
    tidy = long.pivot_table(index=keys, columns="band", values="value").reset_index()
    tidy.columns.name = None
    return wio.save(tidy, out_name or f"{source}_{tag}")
