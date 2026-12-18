"""
Multitemporal Land Use / Land Cover (LULC) Comparison Module

This module provides tools for multitemporal LULC comparison analysis,
transition matrices (crosstabulation), spatial change mapping, gain/loss accounting,
and automated reporting.
"""

import os
import math
import logging
import warnings
from typing import Optional, Dict, Any, List, Tuple, Union, Sequence

import ee
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.transform import array_bounds, from_origin
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds
from shapely.geometry import box, shape
from shapely.ops import unary_union
from shapely.validation import make_valid
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .ee_config import ensure_ee_initialized
from .classification_scheme import LULC_Scheme_Manager
from .trajectory import build_trajectory
from .input_utils import shapefile_validator

logger = logging.getLogger(__name__)

M_PER_DEG = 111_320.0
NODATA = -9999


def is_ee_source(src: Any) -> bool:
    """Check whether a source path points to a Google Earth Engine asset."""
    return str(src).startswith(("projects/", "users/"))


def src_info(src: str, aoi_ll: gpd.GeoDataFrame, m_per_deg: float = M_PER_DEG) -> Dict[str, Any]:
    """
    Retrieve native resolution (m) of a raster map and verify if its footprint touches the AOI.
    
    Parameters
    ----------
    src : str
        Local raster file path or Earth Engine Image asset id.
    aoi_ll : gpd.GeoDataFrame
        Area of Interest GeoDataFrame in geographic coordinates (EPSG:4326).
    m_per_deg : float, default 111320.0
        Meters per degree for geographic CRS resolution conversion.

    Returns
    -------
    dict
        Dictionary containing 'src', 'res_m' (float), and 'hits_aoi' (bool).
    """
    aoi_geom = aoi_ll.geometry.iloc[0]
    if is_ee_source(src):
        ensure_ee_initialized()
        img = ee.Image(src)
        res = img.select(0).projection().nominalScale().getInfo()
        hit = img.geometry().intersects(ee.Geometry(aoi_geom.__geo_interface__), ee.ErrorMargin(1)).getInfo()
    else:
        with rasterio.open(src) as ds:
            if ds.crs is None:
                raise ValueError(f"{src} has no CRS defined")
            hit = box(*transform_bounds(ds.crs, "EPSG:4326", *ds.bounds)).intersects(aoi_geom)
            if ds.crs.is_geographic:
                res = abs(ds.res[1]) * m_per_deg
            else:
                res = abs(ds.res[1]) * ds.crs.linear_units_factor[1]
    return dict(src=src, res_m=float(res), hits_aoi=bool(hit))


def build_grid(aoi_ll: gpd.GeoDataFrame, res_m: float, max_pixels: int = 150_000_000) -> Dict[str, Any]:
    """
    Build common analysis grid in the estimated UTM zone of the AOI centroid.

    Parameters
    ----------
    aoi_ll : gpd.GeoDataFrame
        AOI GeoDataFrame in EPSG:4326.
    res_m : float
        Target resolution in meters.
    max_pixels : int, default 150,000,000
        Safety limit for total in-memory grid cell count.

    Returns
    -------
    dict
        Grid specification dictionary (crs, transform, width, height, res_m, x0, y1, aoi_utm).
    """
    utm = aoi_ll.estimate_utm_crs()
    aoi_utm = aoi_ll.to_crs(utm)
    minx, miny, maxx, maxy = aoi_utm.total_bounds
    x0 = math.floor(minx / res_m) * res_m
    y1 = math.ceil(maxy / res_m) * res_m
    width = int(math.ceil((maxx - x0) / res_m))
    height = int(math.ceil((y1 - miny) / res_m))

    if width * height > max_pixels:
        raise ValueError(
            f"Grid is {width} x {height} = {width * height:,} pixels (limit {max_pixels:,}). "
            "Use a smaller AOI or a coarser target_res_m."
        )

    return dict(
        crs=utm,
        transform=from_origin(x0, y1, res_m, res_m),
        width=width,
        height=height,
        res_m=res_m,
        x0=x0,
        y1=y1,
        aoi_utm=aoi_utm,
    )


def to_ids(arr: np.ndarray, label: str = "map", nodata: int = NODATA) -> np.ndarray:
    """Validate that valid grid pixels are whole numbers and cast float32 grid to int32."""
    valid = arr != nodata
    if np.any(valid & (arr != np.round(arr))):
        raise ValueError(f"{label} contains non-integer class values")
    return arr.astype(np.int32)


def read_local(path: str, grid: Dict[str, Any], nodata: int = NODATA) -> np.ndarray:
    """Reproject local raster band onto common target grid using nearest neighbor resampling."""
    dst = np.full((grid["height"], grid["width"]), nodata, dtype=np.float32)
    with rasterio.open(path) as ds:
        reproject(
            source=rasterio.band(ds, 1),
            destination=dst,
            dst_transform=grid["transform"],
            dst_crs=CRS.from_user_input(grid["crs"]),
            src_nodata=ds.nodata,
            dst_nodata=nodata,
            resampling=Resampling.nearest,
        )
    return dst


def read_ee(asset: str, grid: Dict[str, Any], tile: int = 2048, nodata: int = NODATA) -> np.ndarray:
    """
    Pull an Earth Engine image onto the common UTM grid in tiles using computePixels.
    """
    ensure_ee_initialized()
    img = ee.Image(asset).select(0).toFloat().unmask(nodata, False)
    out = np.full((grid["height"], grid["width"]), nodata, dtype=np.float32)
    res = grid["res_m"]
    crs_code = f"EPSG:{grid['crs'].to_epsg()}"
    
    for r in range(0, grid["height"], tile):
        for c in range(0, grid["width"], tile):
            h = min(tile, grid["height"] - r)
            w = min(tile, grid["width"] - c)
            req = dict(
                expression=img,
                fileFormat="NUMPY_NDARRAY",
                grid=dict(
                    dimensions=dict(width=w, height=h),
                    affineTransform=dict(
                        scaleX=res, shearX=0, translateX=grid["x0"] + c * res,
                        shearY=0, scaleY=-res, translateY=grid["y1"] - r * res,
                    ),
                    crsCode=crs_code,
                ),
            )
            arr = ee.data.computePixels(req)
            out[r:r + h, c:c + w] = arr[arr.dtype.names[0]]
    return out


def read_map(
    src: str,
    grid: Dict[str, Any],
    label: str = "map",
    extra_nodata: tuple = (),
    nodata: int = NODATA
) -> np.ndarray:
    """Read either an Earth Engine or local raster onto the analysis grid and apply nodata masks."""
    arr = read_ee(src, grid, nodata=nodata) if is_ee_source(src) else read_local(src, grid, nodata=nodata)
    ids = to_ids(arr, label=label, nodata=nodata)
    for v in extra_nodata:
        ids[ids == v] = nodata
    return ids


def _normalize_lookup(lookup: pd.DataFrame) -> pd.DataFrame:
    """Validate class identity and provide the sorted IDs required by searchsorted."""
    if not {"id", "name"}.issubset(lookup.columns) or lookup.empty:
        raise ValueError("Lookup requires id and name columns and at least one class")
    lk = lookup.copy()
    ids = pd.to_numeric(lk["id"], errors="coerce")
    if ids.isna().any() or (ids % 1 != 0).any() or pd.api.types.is_bool_dtype(ids):
        raise ValueError("Lookup IDs must be integers")
    lk["id"] = ids.astype("int64")
    lk["name"] = lk["name"].astype("string").str.strip()
    if lk["name"].fillna("").eq("").any():
        raise ValueError("Lookup class names cannot be blank")
    for column, label in (("id", "IDs"), ("name", "names")):
        duplicates = lk.loc[lk[column].duplicated(), column]
        if not duplicates.empty:
            raise ValueError(f"Duplicate {label} in lookup: {duplicates.tolist()}")
    return lk.sort_values("id").reset_index(drop=True)


def load_lookup_table(path: str) -> pd.DataFrame:
    """
    Load and validate a classification lookup CSV using LULC_Scheme_Manager.
    
    Returns DataFrame with columns ['id', 'name', 'color'].
    """
    df_raw = pd.read_csv(path)
    manager = LULC_Scheme_Manager()
    id_col, name_col, color_col = manager.auto_detect_csv_columns(df_raw)
    if not id_col or not name_col:
        raise ValueError(f"Lookup table needs recognizable ID and Name columns. Found: {list(df_raw.columns)}")
    
    # Validate before the scheme manager can truncate fractional IDs.
    df_raw = _normalize_lookup(df_raw.rename(columns={id_col: "id", name_col: "name"}))
    ok, msg = manager.process_csv_upload(df_raw, "id", "name", color_col)
    if not ok:
        raise ValueError(f"Failed to process classification scheme from {path}: {msg}")
        
    manager.finalize_csv_upload()
    lk = manager.get_dataframe().rename(
        columns={"ID": "id", "Land Cover Class": "name", "Color Palette": "color"}
    )
    return lk


def load_aoi_geometry(src: Union[str, gpd.GeoDataFrame]) -> gpd.GeoDataFrame:
    """
    Load and dissolve AOI into a single-row GeoDataFrame in EPSG:4326.
    Supports Earth Engine FeatureCollection assets, local shapefiles, GeoJSON, and GeoDataFrames.
    """
    if isinstance(src, gpd.GeoDataFrame):
        gdf = src
        if gdf.crs is None or gdf.crs != "EPSG:4326":
            gdf = gdf.to_crs("EPSG:4326")
    elif is_ee_source(src):
        ensure_ee_initialized()
        geom = shape(ee.FeatureCollection(src).geometry().getInfo())
        gdf = gpd.GeoDataFrame(geometry=[geom], crs="EPSG:4326")
    else:
        raw_gdf = gpd.read_file(src)
        validator = shapefile_validator(verbose=False)
        gdf = validator.validate_and_fix_geometry(raw_gdf, geometry="polygon")
        if gdf is None or len(gdf) == 0:
            raise ValueError(f"AOI geometry validation failed for {src}")
            
    geom = make_valid(unary_union(list(gdf.geometry)))
    return gpd.GeoDataFrame(geometry=[geom], crs="EPSG:4326")


def _normalize_maps(
    maps: Union[Dict[int, str], Sequence[Tuple[int, str]]]
) -> List[Tuple[int, str]]:
    """Normalize {year: src} or [(year, src), ...] into a sorted list of (year, src)."""
    items = list(maps.items()) if isinstance(maps, dict) else list(maps)
    if len(items) < 2:
        raise ValueError(f"At least 2 time steps are required, got {len(items)}")
    seen = set()
    normalized = []
    for year, src in items:
        y = int(year)
        if y in seen:
            raise ValueError(f"Duplicate year in maps: {y}")
        seen.add(y)
        normalized.append((y, src))
    return sorted(normalized, key=lambda x: x[0])


def _comparison_pairs(years: List[int]) -> List[Tuple[int, int]]:
    """Return consecutive pairs plus overall (first, last) when 3+ years are provided."""
    pairs = [(years[i], years[i + 1]) for i in range(len(years) - 1)]
    if len(years) >= 3:
        pairs.append((years[0], years[-1]))
    return pairs


def _pair_aligned(aligned: Dict[str, Any], y1: int, y2: int) -> Dict[str, Any]:
    """Build a 2-timestep aligned view for pair (y1, y2) using pixels valid in both years."""
    valid_by_year = aligned["valid_by_year"]
    v1, v2 = valid_by_year[y1], valid_by_year[y2]
    valid = v1 & v2
    if not valid.any():
        raise ValueError(f"No pixels are valid in both {y1} and {y2} inside the AOI")
    aoi_mask = aligned["aoi_mask"]
    px_ha = aligned["px_ha"]
    n_aoi = int(aoi_mask.sum())
    area_summary = pd.DataFrame(
        [
            ("AOI area, vector", aligned["grid"]["aoi_utm"].area.sum() / 10_000),
            ("AOI area, raster", n_aoi * px_ha),
            (f"Included (valid in {y1} and {y2})", int(valid.sum()) * px_ha),
            (f"Excluded: nodata in {y1} only", int((aoi_mask & ~v1 & v2).sum()) * px_ha),
            (f"Excluded: nodata in {y2} only", int((aoi_mask & v1 & ~v2).sum()) * px_ha),
            ("Excluded: nodata in both", int((aoi_mask & ~v1 & ~v2).sum()) * px_ha),
            ("Excluded total", (n_aoi - int(valid.sum())) * px_ha),
        ],
        columns=["item", "area_ha"],
    )
    area_summary["pct_of_aoi_raster"] = np.where(
        area_summary["item"] == "AOI area, vector", np.nan, area_summary["area_ha"] / (n_aoi * px_ha) * 100
    )
    infos = aligned["infos"]
    info = pd.DataFrame(
        [
            ("t1 source", infos[y1]["src"]), ("t1 year", y1),
            ("t2 source", infos[y2]["src"]), ("t2 year", y2),
            ("t1 native resolution (m)", round(infos[y1]["res_m"], 2)),
            ("t2 native resolution (m)", round(infos[y2]["res_m"], 2)),
            ("analysis CRS", aligned["grid"]["crs"].to_string()),
            ("analysis resolution (m)", aligned["grid"]["res_m"]),
            ("grid size (cols x rows)", f"{aligned['grid']['width']} x {aligned['grid']['height']}"),
            ("resampling", "nearest neighbour"),
        ],
        columns=["item", "value"],
    )
    return dict(
        a1=aligned["arrays"][y1],
        a2=aligned["arrays"][y2],
        valid=valid,
        grid=aligned["grid"],
        px_ha=px_ha,
        area_summary=area_summary,
        info=info,
        aoi_mask=aoi_mask,
    )


def validate_and_align(
    maps: Union[Dict[int, str], Sequence[Tuple[int, str]]],
    aoi_src: Union[str, gpd.GeoDataFrame],
    lookup: pd.DataFrame,
    target_res_m: Optional[float] = None,
    max_res_ratio: float = 2.0,
    max_pixels: int = 150_000_000,
    extra_nodata: tuple = (),
    nodata: int = NODATA
) -> Dict[str, Any]:
    """
    Complete validation and alignment workflow for multitemporal LULC comparisons (2 or more years).
    """
    sorted_maps = _normalize_maps(maps)
    years = [y for y, _ in sorted_maps]

    aoi_ll = load_aoi_geometry(aoi_src)
    infos = {y: src_info(src, aoi_ll) for y, src in sorted_maps}

    for y, inf in infos.items():
        if not inf["hits_aoi"]:
            raise ValueError(f"{y} map does not overlap the AOI")

    res_vals = [inf["res_m"] for inf in infos.values()]
    ratio = max(res_vals) / min(res_vals)
    if ratio > max_res_ratio:
        res_str = ", ".join(f"{y}: {infos[y]['res_m']:.1f} m" for y in years)
        raise ValueError(f"Resolutions differ too much ({res_str}; ratio {ratio:.1f} > {max_res_ratio})")

    res = target_res_m or round(infos[years[0]]["res_m"], 1)
    grid = build_grid(aoi_ll, res, max_pixels=max_pixels)

    arrays = {y: read_map(src, grid, label=str(y), extra_nodata=extra_nodata, nodata=nodata) for y, src in sorted_maps}

    aoi_mask = rasterize(
        [(grid["aoi_utm"].geometry.iloc[0], 1)],
        out_shape=(grid["height"], grid["width"]),
        transform=grid["transform"],
        fill=0,
        dtype="uint8",
    ).astype(bool)

    if not aoi_mask.any():
        raise ValueError("AOI is smaller than one pixel on the grid")

    known_ids = set(lookup["id"])
    valid_by_year: Dict[int, np.ndarray] = {}
    for y in years:
        arr = arrays[y]
        v = arr != nodata
        missing = sorted(set(np.unique(arr[aoi_mask & v]).tolist()) - known_ids)
        if missing:
            raise ValueError(f"{y}: class IDs not in lookup table: {missing}")
        valid_by_year[y] = aoi_mask & v

    valid_all = np.logical_and.reduce(list(valid_by_year.values()))
    valid_any = np.logical_or.reduce(list(valid_by_year.values()))
    if len(years) >= 3 and (valid_any & ~valid_all).any():
        diff_px = int((valid_any & ~valid_all).sum())
        msg = (
            f"Nodata pixels differ across years ({diff_px:,} AOI pixels valid in some years but not others). "
            "Per-pair valid masks will be used, so total included area may differ between transition pairs."
        )
        logger.warning(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)

    px_ha = res ** 2 / 10_000
    n_aoi = int(aoi_mask.sum())

    base = dict(
        years=years,
        arrays=arrays,
        valid_by_year=valid_by_year,
        infos=infos,
        grid=grid,
        px_ha=px_ha,
        aoi_mask=aoi_mask,
    )

    if len(years) == 2:
        pair_view = _pair_aligned(base, years[0], years[1])
        base.update(pair_view)
        return base

    # Summary tables for 3+ years
    rows = [
        ("AOI area, vector", grid["aoi_utm"].area.sum() / 10_000),
        ("AOI area, raster", n_aoi * px_ha),
        ("Included in all years", int(valid_all.sum()) * px_ha),
    ]
    for y in years:
        v = valid_by_year[y]
        rows.append((f"Valid in {y}", int(v.sum()) * px_ha))
        rows.append((f"Excluded (nodata) in {y}", int((aoi_mask & ~v).sum()) * px_ha))
    area_summary = pd.DataFrame(rows, columns=["item", "area_ha"])
    area_summary["pct_of_aoi_raster"] = np.where(
        area_summary["item"] == "AOI area, vector", np.nan, area_summary["area_ha"] / (n_aoi * px_ha) * 100
    )

    info_rows = [(f"{y} source", infos[y]["src"]) for y in years]
    info_rows += [(f"{y} native resolution (m)", round(infos[y]["res_m"], 2)) for y in years]
    info_rows += [
        ("analysis CRS", grid["crs"].to_string()),
        ("analysis resolution (m)", res),
        ("grid size (cols x rows)", f"{grid['width']} x {grid['height']}"),
        ("resampling", "nearest neighbour"),
    ]
    info = pd.DataFrame(info_rows, columns=["item", "value"])

    base["area_summary"] = area_summary
    base["info"] = info
    return base


def run_crosstab(
    aligned: Dict[str, Any],
    lookup: pd.DataFrame,
    t1_year: Optional[int] = None,
    t2_year: Optional[int] = None
) -> Dict[str, Any]:
    """
    Compute transition matrices and summary statistics between two classified time periods.
    """
    if t1_year is None or t2_year is None:
        info_dict = dict(zip(aligned["info"]["item"], aligned["info"]["value"]))
        y1 = t1_year if t1_year is not None else info_dict.get("t1 year", "t1")
        y2 = t2_year if t2_year is not None else info_dict.get("t2 year", "t2")
    else:
        y1, y2 = t1_year, t2_year

    lookup = _normalize_lookup(lookup)
    ids = lookup["id"].to_numpy()
    names = lookup["name"].to_numpy()
    n = len(ids)
    a1, a2, valid = aligned["a1"], aligned["a2"], aligned["valid"]

    i1 = np.searchsorted(ids, a1[valid])
    i2 = np.searchsorted(ids, a2[valid])
    counts = np.bincount(i1 * n + i2, minlength=n * n).reshape(n, n)
    area = counts * aligned["px_ha"]
    total = area.sum()

    wide = pd.DataFrame(area, index=names, columns=names)
    wide["Total"] = wide.sum(axis=1)
    wide.loc["Total"] = wide.sum()
    wide.index.name = f"t1 {y1} (rows) / t2 {y2} (columns)"

    ii, jj = np.nonzero(counts)
    long = pd.DataFrame({
        "t1_id": ids[ii], "t1_class": names[ii], "t2_id": ids[jj], "t2_class": names[jj],
        "area_ha": area[ii, jj],
    })
    long["pct_of_included"] = long["area_ha"] / total * 100
    long["type"] = np.where(long["t1_id"] == long["t2_id"], "persistence", "change")
    long = long.sort_values("area_ha", ascending=False).reset_index(drop=True)

    rows, cols, diag = area.sum(axis=1), area.sum(axis=0), np.diag(area)
    area_t1 = pd.DataFrame({"id": ids, "class": names, "area_ha": rows, "pct": rows / total * 100})
    area_t2 = pd.DataFrame({"id": ids, "class": names, "area_ha": cols, "pct": cols / total * 100})
    gain_loss = pd.DataFrame({
        "id": ids, "class": names, "t1_ha": rows, "t2_ha": cols,
        "gain_ha": cols - diag, "loss_ha": rows - diag, "net_ha": cols - rows, "persistence_ha": diag,
    })

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(rows[:, None] > 0, area / rows[:, None], np.nan)
    wide_ratio = pd.DataFrame(ratio, index=names, columns=names)
    wide_ratio["Total"] = wide_ratio.sum(axis=1).where(rows > 0)
    wide_ratio.index.name = f"t1 {y1} (rows) / t2 {y2} (columns)"

    long_ratio = pd.DataFrame({
        "t1_id": ids[ii], "t1_class": names[ii], "t2_id": ids[jj], "t2_class": names[jj],
        "ratio": ratio[ii, jj],
    })
    long_ratio["type"] = np.where(long_ratio["t1_id"] == long_ratio["t2_id"], "persistence", "change")
    long_ratio = long_ratio.sort_values(["t1_id", "ratio"], ascending=[True, False]).reset_index(drop=True)

    top10 = long[long["type"] == "change"].head(10).reset_index(drop=True)
    return dict(
        wide=wide, long=long, wide_ratio=wide_ratio, long_ratio=long_ratio,
        area_t1=area_t1, area_t2=area_t2, gain_loss=gain_loss, top10=top10,
    )


def _format_deg(val: float, pos_hemi: str, neg_hemi: str, decimals: int) -> str:
    """Format decimal degrees with hemisphere suffix."""
    if abs(val) < 1e-9:
        return f"{0.0:.{decimals}f}°"
    hemi = pos_hemi if val > 0 else neg_hemi
    return f"{abs(val):.{decimals}f}°{hemi}"


def _map_axes(
    cat: np.ndarray,
    g: Dict[str, Any],
    colors: List[str],
    labels: List[str],
    title: str,
    hide_nodata_legend: bool = False,
) -> plt.Figure:
    """Internal plotting utility for categorical raster maps in geographic degrees (EPSG:4326)."""
    dst_crs = CRS.from_epsg(4326)
    src_crs = CRS.from_user_input(g["crs"])
    if src_crs != dst_crs:
        h, w = cat.shape
        left, bottom, right, top = array_bounds(h, w, g["transform"])
        dst_transform, dst_w, dst_h = calculate_default_transform(
            src_crs, dst_crs, w, h, left, bottom, right, top
        )
        cat_ll = np.zeros((dst_h, dst_w), dtype=cat.dtype)
        reproject(
            source=cat,
            destination=cat_ll,
            src_transform=g["transform"],
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=0,
            resampling=Resampling.nearest,
        )
        aoi_ll = g["aoi_utm"].to_crs(dst_crs)
        xmin, ymin, xmax, ymax = array_bounds(dst_h, dst_w, dst_transform)
    else:
        cat_ll = cat
        aoi_ll = g["aoi_utm"]
        xmin, ymin, xmax, ymax = array_bounds(*cat.shape, g["transform"])

    cmap = ListedColormap(colors)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(
        cat_ll,
        cmap=cmap,
        vmin=0,
        vmax=len(colors) - 1,
        extent=(xmin, xmax, ymin, ymax),
        interpolation="nearest",
    )
    aoi_ll.boundary.plot(ax=ax, color="black", lw=0.6)
    legend_items = list(zip(colors[1:], labels[1:])) if hide_nodata_legend else list(zip(colors, labels))
    ax.legend(
        handles=[Patch(facecolor=c, edgecolor="grey", label=l) for c, l in legend_items],
        loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8
    )
    ax.set_title(title)

    x_dec = max(0, min(4, -math.floor(math.log10(max(xmax - xmin, 1e-6) / 7))))
    y_dec = max(0, min(4, -math.floor(math.log10(max(ymax - ymin, 1e-6) / 7))))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _format_deg(v, "E", "W", x_dec)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _format_deg(v, "N", "S", y_dec)))

    ax.set_xlabel("Longitude (°), EPSG:4326")
    ax.set_ylabel("Latitude (°)")
    cos_lat = math.cos(math.radians(0.5 * (ymin + ymax)))
    ax.set_aspect(1.0 / cos_lat if cos_lat > 1e-6 else 1.0)
    fig.tight_layout()
    return fig


def plot_gain_loss(
    gl: pd.DataFrame,
    t1_year: Optional[int] = None,
    t2_year: Optional[int] = None
) -> plt.Figure:
    """
    Plot horizontal bar chart of gain and loss per LULC class, including net change markers and area labels.
    """
    d = gl.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, 0.5 * len(d) + 2.5))
    y_positions = np.arange(len(d))

    # Horizontal bars for Loss and Gain
    ax.barh(y_positions, -d["loss_ha"] / 1000, color="#d32f2f", label="Loss", height=0.6)
    ax.barh(y_positions, d["gain_ha"] / 1000, color="#2e7d32", label="Gain", height=0.6)

    # Net change marker dot with white border
    ax.scatter(d["net_ha"] / 1000, y_positions, color="black", s=45, zorder=5, label="Net (Gain - Loss)", edgecolors="white", linewidths=0.6)

    # Data value labels on bars
    for y, (gain, loss) in enumerate(zip(d["gain_ha"], d["loss_ha"])):
        if pd.notna(gain) and gain > 0:
            ax.text(gain / 1000, y, f" {gain:,.0f} ha", va="center", ha="left", fontsize=8, color="#1b5e20", fontweight="bold")
        if pd.notna(loss) and loss > 0:
            ax.text(-loss / 1000, y, f"{loss:,.0f} ha ", va="center", ha="right", fontsize=8, color="#b71c1c", fontweight="bold")

    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(d["class"])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):,.0f}k"))
    ax.set_xlabel("Area ('000 ha; negative = loss, positive = gain)")

    # Expand x-limits to prevent labels from being cut off
    x_vals = np.concatenate([-d["loss_ha"] / 1000, d["gain_ha"] / 1000, d["net_ha"] / 1000])
    max_val = max(abs(x_vals.min()), abs(x_vals.max())) if len(x_vals) > 0 else 0.0
    x_span = max_val * 1.35 if max_val > 0 else 1.0
    ax.set_xlim(-x_span, x_span)

    t1_str = str(t1_year) if t1_year is not None else "t1"
    t2_str = str(t2_year) if t2_year is not None else "t2"
    ax.set_title(f"Gain and loss per class, {t1_str} to {t2_str}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


_CHANGE_MAP_COLORS = ["#ffffff", "#d9d9d9", "#e65100"]
_CHANGE_MAP_LABELS = ["Excluded", "Unchanged", "Changed"]

_CLASS_MAP_COLORS = ["#ffffff", "#efefef", "#7a9cc6", "#2e7d32", "#c62828"]
_CLASS_MAP_LABELS = ["Excluded", "Other classes", "No change", "Gain", "Loss"]


def _resolve_pair_years(
    aligned: Dict[str, Any],
    t1_year: Optional[int],
    t2_year: Optional[int],
) -> Tuple[Any, Any]:
    if t1_year is not None and t2_year is not None:
        return t1_year, t2_year
    info_dict = dict(zip(aligned["info"]["item"], aligned["info"]["value"]))
    return (
        info_dict.get("t1 year", "t1") if t1_year is None else t1_year,
        info_dict.get("t2 year", "t2") if t2_year is None else t2_year,
    )


def _build_change_map_array(aligned: Dict[str, Any]) -> np.ndarray:
    a1, a2, valid = aligned["a1"], aligned["a2"], aligned["valid"]
    cat = np.zeros(a1.shape, np.uint8)
    cat[valid] = 1
    cat[valid & (a1 != a2)] = 2
    return cat


def _build_class_map_array(aligned: Dict[str, Any], class_id: int) -> np.ndarray:
    a1, a2, valid = aligned["a1"], aligned["a2"], aligned["valid"]
    in1, in2 = a1 == class_id, a2 == class_id
    cat = np.zeros(a1.shape, np.uint8)
    cat[valid] = 1
    cat[valid & in1 & in2] = 2
    cat[valid & ~in1 & in2] = 3
    cat[valid & in1 & ~in2] = 4
    return cat


def _write_categorical_raster(
    cat: np.ndarray,
    grid: Dict[str, Any],
    tif_path: str,
    legend_path: str,
    labels: Sequence[str],
    colors: Sequence[str],
    nodata: int = 0,
) -> Tuple[str, str]:
    """Write a uint8 categorical GeoTIFF (LZW) and matching legend CSV."""
    if isinstance(nodata, (bool, np.bool_)) or not isinstance(nodata, (int, np.integer)) or not 0 <= nodata <= 255:
        raise ValueError("nodata must be an integer in the uint8 range")
    if len(labels) != len(colors) or not 2 <= len(labels) <= 256:
        raise ValueError("labels and colors must have matching lengths between 2 and 256")
    if 1 <= nodata < len(labels):
        raise ValueError("nodata conflicts with a legend code")
    cat = np.asarray(cat)
    if cat.shape != (grid["height"], grid["width"]):
        raise ValueError("cat shape must match the grid")
    if cat.dtype.kind not in "iuf" or not np.all(np.isfinite(cat)):
        raise ValueError("cat must contain finite integer category codes")
    if np.any(cat < 0) or np.any(cat >= len(labels)) or np.any(cat != np.floor(cat)):
        raise ValueError("cat contains invalid category codes")
    output = cat.astype(np.uint8, copy=True)
    output[cat == 0] = nodata
    os.makedirs(os.path.dirname(os.path.abspath(tif_path)), exist_ok=True)
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=grid["height"],
        width=grid["width"],
        count=1,
        dtype="uint8",
        crs=grid["crs"],
        transform=grid["transform"],
        nodata=nodata,
        compress="lzw",
    ) as dst:
        dst.write(output, 1)

    pd.DataFrame({
        "code": range(1, len(labels)),
        "label": list(labels[1:]),
        "color": list(colors[1:]),
    }).to_csv(legend_path, index=False)
    return tif_path, legend_path


def export_map_raster(
    out_dir: str,
    name: str,
    mode: str = "custom",
    aligned: Optional[Dict[str, Any]] = None,
    class_id: Optional[int] = None,
    cat: Optional[np.ndarray] = None,
    grid: Optional[Dict[str, Any]] = None,
    labels: Optional[Sequence[str]] = None,
    colors: Optional[Sequence[str]] = None,
    nodata: int = 0,
) -> Tuple[str, str]:
    """
    Export a categorical LULC raster (GeoTIFF + legend CSV).

    Modes:
    - ``"change"``: binary changed vs. unchanged map from ``aligned``.
    - ``"class"``: persistence/gain/loss map for ``class_id`` from ``aligned``.
    - ``"custom"``: any user-supplied ``cat`` array with ``grid``, ``labels``, and ``colors``.
    """
    if mode == "change":
        if aligned is None:
            raise ValueError("aligned is required when mode='change'")
        cat = _build_change_map_array(aligned)
        grid = aligned["grid"]
        labels, colors = _CHANGE_MAP_LABELS, _CHANGE_MAP_COLORS
    elif mode == "class":
        if aligned is None or class_id is None:
            raise ValueError("aligned and class_id are required when mode='class'")
        cat = _build_class_map_array(aligned, int(class_id))
        grid = aligned["grid"]
        labels, colors = _CLASS_MAP_LABELS, _CLASS_MAP_COLORS
    elif mode == "custom":
        if cat is None or grid is None or labels is None or colors is None:
            raise ValueError("cat, grid, labels, and colors are required when mode='custom'")
    else:
        raise ValueError(f"Unsupported mode: {mode!r}. Expected 'change', 'class', or 'custom'.")

    tif_path = os.path.join(out_dir, f"{name}.tif")
    legend_path = os.path.join(out_dir, f"{name}_legend.csv")
    return _write_categorical_raster(cat, grid, tif_path, legend_path, labels, colors, nodata=nodata)


def plot_change_map(
    aligned: Dict[str, Any],
    t1_year: Optional[int] = None,
    t2_year: Optional[int] = None
) -> plt.Figure:
    """Plot binary map showing changed vs unchanged pixels inside AOI."""
    cat = _build_change_map_array(aligned)
    t1_year, t2_year = _resolve_pair_years(aligned, t1_year, t2_year)
    return _map_axes(
        cat, aligned["grid"], _CHANGE_MAP_COLORS, _CHANGE_MAP_LABELS,
        f"Changed vs unchanged, {t1_year} to {t2_year}",
    )


def plot_class_map(
    aligned: Dict[str, Any],
    class_id: int,
    class_name: str,
    t1_year: Optional[int] = None,
    t2_year: Optional[int] = None
) -> plt.Figure:
    """Plot persistence, gain, and loss map for a specific target class."""
    cat = _build_class_map_array(aligned, class_id)
    t1_year, t2_year = _resolve_pair_years(aligned, t1_year, t2_year)
    return _map_axes(
        cat, aligned["grid"], _CLASS_MAP_COLORS, _CLASS_MAP_LABELS,
        f"{class_name}: gain / loss / no change, {t1_year} to {t2_year}",
    )


_plot_class_map_fn = plot_class_map


def plot_top_changes(
    top: pd.DataFrame,
    lookup: pd.DataFrame,
    t1_year: Optional[int] = None,
    t2_year: Optional[int] = None
) -> plt.Figure:
    """Plot bar chart of top spatial transition pairs."""
    colors = dict(zip(lookup["id"], lookup["color"]))
    d = top.iloc[::-1].reset_index(drop=True)
    bar_colors = [
        c if isinstance(c, str) and c.startswith("#") else "#546e7a"
        for c in (colors.get(i) for i in d["t2_id"])
    ]
    labels = [f"{a}  →  {b}" for a, b in zip(d["t1_class"], d["t2_class"])]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(d) + 2))
    ax.barh(labels, d["area_ha"], color=bar_colors)
    for y, v in enumerate(d["area_ha"]):
        ax.text(v, y, f" {v:,.0f} ha", va="center", fontsize=8)
    if len(d["area_ha"]) > 0 and max(d["area_ha"]) > 0:
        ax.set_xlim(0, max(d["area_ha"]) * 1.25)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Area (ha)")
    t1_str = str(t1_year) if t1_year is not None else "t1"
    t2_str = str(t2_year) if t2_year is not None else "t2"
    ax.set_title(f"Top 10 LULC changes, {t1_str} to {t2_str}")
    fig.tight_layout()
    return fig


def compute_area_timeseries(aligned: Dict[str, Any], lookup: pd.DataFrame) -> pd.DataFrame:
    """Compute per-class area (ha) and share (%) across all aligned years."""
    lookup = _normalize_lookup(lookup)
    ids = lookup["id"].to_numpy()
    names = lookup["name"].to_numpy()
    df = pd.DataFrame({"id": ids, "class": names})
    px_ha = aligned["px_ha"]
    for y in aligned["years"]:
        arr = aligned["arrays"][y]
        valid = aligned["valid_by_year"][y]
        idx = np.searchsorted(ids, arr[valid])
        counts = np.bincount(idx, minlength=len(ids))
        area = counts * px_ha
        total = area.sum()
        df[f"{y}_ha"] = area
        df[f"{y}_pct"] = area / total * 100 if total > 0 else 0.0
    return df


def save_outputs(
    out_dir: str,
    aligned: Dict[str, Any],
    tables: Dict[str, Any],
    figs: Dict[str, plt.Figure],
    t1_year: Optional[int] = None,
    t2_year: Optional[int] = None
) -> str:
    """
    Save all cross-tabulation tables to a multi-sheet Excel workbook and export figures as PNGs.
    """
    os.makedirs(out_dir, exist_ok=True)
    if t1_year is None or t2_year is None:
        info_dict = dict(zip(aligned["info"]["item"], aligned["info"]["value"]))
        t1_year = info_dict.get("t1 year", "t1")
        t2_year = info_dict.get("t2 year", "t2")
    xlsx = os.path.join(out_dir, f"lulc_crosstab_{t1_year}_{t2_year}.xlsx")
    sheets = {
        "info": (aligned["info"], False, 2),
        "area_summary": (aligned["area_summary"], False, 2),
        "crosstab_wide": (tables["wide"], True, 2),
        "crosstab_long": (tables["long"], False, 2),
        "crosstab_wide_ratio": (tables["wide_ratio"], True, 4),
        "crosstab_long_ratio": (tables["long_ratio"], False, 4),
        "area_t1": (tables["area_t1"], False, 2),
        "area_t2": (tables["area_t2"], False, 2),
        "gain_loss": (tables["gain_loss"], False, 2),
        "top10_changes": (tables["top10"], False, 2),
    }
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        for name, (df, keep_index, decimals) in sheets.items():
            df.round(decimals).to_excel(xw, sheet_name=name, index=keep_index)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(width + 2, 60)
    for name, fig in figs.items():
        fig_path = os.path.join(out_dir, f"{name}.png")
        os.makedirs(os.path.dirname(fig_path), exist_ok=True)
        fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    return xlsx


def _auto_focus_ids(target_fc: Any, lookup: pd.DataFrame, gl: pd.DataFrame) -> List[int]:
    """Resolve focus_class_id specification into a list of integer class IDs."""
    if target_fc is None:
        return []
    if isinstance(target_fc, str) and target_fc.lower() == "all":
        return lookup["id"].tolist()
    if isinstance(target_fc, str) and target_fc.lower() == "auto":
        return [int(gl.loc[(gl["gain_ha"] + gl["loss_ha"]).idxmax(), "id"])]
    if isinstance(target_fc, (list, tuple, set)):
        return [int(i) for i in target_fc]
    return [int(target_fc)]


class lulc_comparison:
    """
    Multitemporal Land Use / Land Cover (LULC) Comparison and Crosstabulation Engine.

    Supports 2 or more time steps via `maps={year: src, ...}` (or `[(year, src), ...]`).
    For 2 years, produces a single transition analysis; for 3+ years, analyses all
    consecutive pairs, the overall (first -> last) pair, and a class area time series.
    """
    def __init__(
        self,
        maps: Union[Dict[int, str], Sequence[Tuple[int, str]]],
        aoi_src: Union[str, gpd.GeoDataFrame],
        lookup_csv: Union[str, pd.DataFrame],
        out_dir: Optional[str] = None,
        focus_class_id: Any = "auto",
        target_res_m: Optional[float] = None,
        max_res_ratio: float = 2.0,
        max_pixels: int = 150_000_000,
        extra_nodata: tuple = (),
        nodata: int = NODATA,
        m_per_deg: float = M_PER_DEG,
        ee_project: Optional[str] = None,
    ):
        sorted_maps = _normalize_maps(maps)
        self.maps: Dict[int, str] = dict(sorted_maps)
        self.years: List[int] = [y for y, _ in sorted_maps]
        self.aoi_src = aoi_src
        self.lookup_csv = lookup_csv
        self.out_dir = out_dir
        self.focus_class_id = focus_class_id
        self.target_res_m = target_res_m
        self.max_res_ratio = max_res_ratio
        self.max_pixels = max_pixels
        self.extra_nodata = extra_nodata
        self.nodata = nodata
        self.m_per_deg = m_per_deg
        self.ee_project = ee_project

        self.lookup: Optional[pd.DataFrame] = None
        self.aoi_ll: Optional[gpd.GeoDataFrame] = None
        self.infos: Optional[Dict[int, Dict[str, Any]]] = None
        self.aligned: Optional[Dict[str, Any]] = None
        self.tables: Optional[Dict[str, Any]] = None
        self.figures: Dict[str, plt.Figure] = {}

    def load_inputs(self) -> Dict[str, Any]:
        """Load classification scheme, dissolved AOI, and source metadata for each year."""
        if isinstance(self.lookup_csv, pd.DataFrame):
            self.lookup = _normalize_lookup(self.lookup_csv)
        else:
            self.lookup = load_lookup_table(self.lookup_csv)

        if isinstance(self.aoi_src, gpd.GeoDataFrame):
            self.aoi_ll = self.aoi_src
        else:
            self.aoi_ll = load_aoi_geometry(self.aoi_src)

        self.infos = {
            y: src_info(src, self.aoi_ll, m_per_deg=self.m_per_deg)
            for y, src in self.maps.items()
        }
        return dict(lookup=self.lookup, aoi=self.aoi_ll, infos=self.infos)

    def validate_multitemporal_inputs(self) -> Dict[str, Any]:
        """Validate input coverage, temporal order, and resolutions."""
        if self.infos is None:
            self.load_inputs()
        for y, inf in self.infos.items():
            if not inf["hits_aoi"]:
                raise ValueError(f"{y} map does not overlap the AOI")
        res_vals = [inf["res_m"] for inf in self.infos.values()]
        ratio = max(res_vals) / min(res_vals)
        if ratio > self.max_res_ratio:
            res_str = ", ".join(f"{y}: {self.infos[y]['res_m']:.1f} m" for y in self.years)
            raise ValueError(f"Resolutions differ too much ({res_str}; ratio {ratio:.1f} > {self.max_res_ratio})")
        return dict(infos=self.infos)

    def align(self) -> Dict[str, Any]:
        """Align all rasters to the common target UTM grid and validate class IDs."""
        if self.lookup is None or self.aoi_ll is None:
            self.load_inputs()
        self.aligned = validate_and_align(
            maps=self.maps,
            aoi_src=self.aoi_ll,
            lookup=self.lookup,
            target_res_m=self.target_res_m,
            max_res_ratio=self.max_res_ratio,
            max_pixels=self.max_pixels,
            extra_nodata=self.extra_nodata,
            nodata=self.nodata,
        )
        return self.aligned

    def validate_and_align(self) -> Dict[str, Any]:
        """Alias for align()."""
        return self.align()

    def _get_pair_aligned(self, y1: int, y2: int) -> Dict[str, Any]:
        if len(self.years) == 2 and (y1, y2) == (self.years[0], self.years[1]):
            return self.aligned
        return _pair_aligned(self.aligned, y1, y2)

    def compute_spatial_transitions(self) -> Dict[str, Any]:
        """Compute transition matrix and change tables (or per-pair + time series for 3+ years)."""
        if self.aligned is None:
            self.align()
        if len(self.years) == 2:
            self.tables = run_crosstab(self.aligned, self.lookup, self.years[0], self.years[1])
            return self.tables

        pairs = _comparison_pairs(self.years)
        pair_tables = {
            (y1, y2): run_crosstab(self._get_pair_aligned(y1, y2), self.lookup, y1, y2)
            for y1, y2 in pairs
        }
        self.tables = {
            "pairs": pair_tables,
            "area_timeseries": compute_area_timeseries(self.aligned, self.lookup),
        }
        return self.tables

    def compute_trajectories(
        self, transition_groups: Optional[Dict[str, Any]] = None,
        y1: Optional[int] = None, y2: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """Group aligned transitions for one period pair, skipping absent mappings."""
        if not transition_groups:
            return None
        y1, y2 = self._pair_or_default(y1, y2)
        if y1 not in self.years or y2 not in self.years or y1 >= y2:
            raise ValueError("Select two available years in chronological order")
        if self.aligned is None:
            self.align()
        pair = self._get_pair_aligned(y1, y2)
        result = build_trajectory(pair, self.lookup, transition_groups)
        if result is not None:
            result.update(grid=pair["grid"], y1=y1, y2=y2)
        return result

    def export_trajectory(
        self, result: Optional[Dict[str, Any]], out_dir: Optional[str] = None,
        nodata: int = 0,
    ) -> Optional[Tuple[str, str, str]]:
        """Write the trajectory GeoTIFF, legend and source-to-destination rules."""
        if result is None:
            return None
        folder = self._resolve_raster_out_dir(out_dir, "trajectory_map")
        name = f"trajectory_map_{result['y1']}_{result['y2']}"
        tif, legend = export_map_raster(
            folder, name, mode="custom", grid=result["grid"], cat=result["cat"],
            labels=result["labels"], colors=result["colors"], nodata=nodata,
        )
        mapping = os.path.join(folder, f"{name}_mapping.csv")
        result["mapping"].to_csv(mapping, index=False)
        return tif, legend, mapping

    def _pair_or_default(self, y1: Optional[int], y2: Optional[int]) -> Tuple[int, int]:
        if y1 is None and y2 is None:
            return self.years[0], self.years[-1]
        if y1 is None or y2 is None:
            raise ValueError("Both y1 and y2 must be provided when specifying a pair")
        return y1, y2

    def _pair_tables(self, y1: int, y2: int) -> Dict[str, Any]:
        if len(self.years) == 2:
            return self.tables
        return self.tables["pairs"][(y1, y2)]

    def plot_gain_loss(self, y1: Optional[int] = None, y2: Optional[int] = None) -> plt.Figure:
        """Plot horizontal gain and loss bar chart with Net markers."""
        if self.tables is None:
            self.compute_spatial_transitions()
        py1, py2 = self._pair_or_default(y1, y2)
        return plot_gain_loss(self._pair_tables(py1, py2)["gain_loss"], py1, py2)

    def plot_change_map(self, y1: Optional[int] = None, y2: Optional[int] = None) -> plt.Figure:
        """Plot binary changed vs unchanged map."""
        if self.aligned is None:
            self.align()
        py1, py2 = self._pair_or_default(y1, y2)
        return plot_change_map(self._get_pair_aligned(py1, py2), py1, py2)

    def _resolve_raster_out_dir(self, out_dir: Optional[str], subfolder: str) -> str:
        if out_dir is not None:
            return out_dir
        if not self.out_dir:
            raise ValueError("No out_dir specified to export raster")
        return os.path.join(self.out_dir, subfolder)

    def export_raster(
        self,
        mode: str = "change",
        out_dir: Optional[str] = None,
        y1: Optional[int] = None,
        y2: Optional[int] = None,
        class_id: Union[int, str, Sequence[int]] = "all",
        cat: Optional[np.ndarray] = None,
        labels: Optional[Sequence[str]] = None,
        colors: Optional[Sequence[str]] = None,
        name: Optional[str] = None,
        nodata: int = 0,
    ) -> Union[Tuple[str, str], Dict[int, Tuple[str, str]]]:
        """
        Export a categorical map raster (GeoTIFF + legend CSV).

        Modes:
        - ``"change"``: binary changed vs. unchanged map.
        - ``"class"``: persistence/gain/loss map(s) for ``class_id`` (int, sequence, or ``"all"``).
        - ``"custom"``: custom categorical array (e.g. trajectory map) with ``cat``, ``labels``, ``colors``.
        """
        if self.aligned is None:
            self.align()
        py1, py2 = self._pair_or_default(y1, y2)
        pair_aligned = self._get_pair_aligned(py1, py2)

        default_subfolders = {
            "change": "change_map",
            "class": "class_maps",
            "custom": "trajectory_map",
        }
        target_dir = self._resolve_raster_out_dir(out_dir, default_subfolders.get(mode, mode))

        if mode == "change":
            return export_map_raster(
                target_dir, name or f"change_map_{py1}_{py2}", mode="change",
                aligned=pair_aligned, nodata=nodata,
            )
        if mode == "class":
            if isinstance(class_id, str) and class_id.lower() == "all":
                cids = [int(i) for i in self.lookup["id"].tolist()]
                return {
                    cid: export_map_raster(
                        target_dir, f"class_map_{cid}_{py1}_{py2}", mode="class",
                        aligned=pair_aligned, class_id=cid, nodata=nodata,
                    )
                    for cid in cids
                }
            if isinstance(class_id, (list, tuple, set)):
                cids = [int(i) for i in class_id]
                return {
                    cid: export_map_raster(
                        target_dir, f"class_map_{cid}_{py1}_{py2}", mode="class",
                        aligned=pair_aligned, class_id=cid, nodata=nodata,
                    )
                    for cid in cids
                }
            cid = int(class_id)
            return export_map_raster(
                target_dir, name or f"class_map_{cid}_{py1}_{py2}", mode="class",
                aligned=pair_aligned, class_id=cid, nodata=nodata,
            )
        return export_map_raster(
            target_dir, name or f"trajectory_map_{py1}_{py2}", mode=mode,
            cat=cat, grid=pair_aligned["grid"], labels=labels, colors=colors, nodata=nodata,
        )

    def _plot_single_class_map(
        self,
        cid: int,
        class_name: Optional[str],
        py1: int,
        py2: int,
    ) -> plt.Figure:
        if class_name is None:
            matching = self.lookup.loc[self.lookup["id"] == cid, "name"]
            class_name = matching.iloc[0] if len(matching) > 0 else f"Class {cid}"
        return _plot_class_map_fn(self._get_pair_aligned(py1, py2), cid, class_name, py1, py2)

    def plot_class_map(
        self,
        class_id: Union[int, str, Sequence[int]],
        class_name: Optional[str] = None,
        y1: Optional[int] = None,
        y2: Optional[int] = None,
    ) -> Union[plt.Figure, Dict[int, plt.Figure]]:
        """Plot persistence/gain/loss map for a class ID, list of IDs, or 'all'."""
        if self.aligned is None:
            self.align()
        py1, py2 = self._pair_or_default(y1, y2)
        if isinstance(class_id, str) and class_id.lower() == "all":
            cids = [int(i) for i in self.lookup["id"].tolist()]
            return {cid: self._plot_single_class_map(cid, None, py1, py2) for cid in cids}
        if isinstance(class_id, (list, tuple, set)):
            cids = [int(i) for i in class_id]
            return {cid: self._plot_single_class_map(cid, None, py1, py2) for cid in cids}
        return self._plot_single_class_map(int(class_id), class_name, py1, py2)

    def plot_top_changes(self, y1: Optional[int] = None, y2: Optional[int] = None) -> plt.Figure:
        """Plot top 10 spatial transition pairs bar chart."""
        if self.tables is None:
            self.compute_spatial_transitions()
        py1, py2 = self._pair_or_default(y1, y2)
        return plot_top_changes(self._pair_tables(py1, py2)["top10"], self.lookup, py1, py2)

    def _plot_pair(self, y1: int, y2: int, target_fc: Any, prefix: str = "") -> Dict[str, plt.Figure]:
        gl = self._pair_tables(y1, y2)["gain_loss"]
        figs = {
            f"{prefix}gain_loss_chart": self.plot_gain_loss(y1, y2),
            f"{prefix}change_map": self.plot_change_map(y1, y2),
        }
        for cid in _auto_focus_ids(target_fc, self.lookup, gl):
            figs[f"{prefix}class_map_{cid}"] = self.plot_class_map(cid, y1=y1, y2=y2)
        figs[f"{prefix}top10_changes"] = self.plot_top_changes(y1, y2)
        return figs

    def plot_all(self, focus_class_id: Any = None) -> Dict[str, plt.Figure]:
        """Generate all figures (for 2 years: single set; for 3+ years: each pair)."""
        if self.tables is None:
            self.compute_spatial_transitions()
        target_fc = focus_class_id if focus_class_id is not None else self.focus_class_id

        if len(self.years) == 2:
            figs = self._plot_pair(self.years[0], self.years[1], target_fc)
        else:
            figs = {}
            for y1, y2 in _comparison_pairs(self.years):
                figs.update(self._plot_pair(y1, y2, target_fc, prefix=f"{y1}_{y2}/"))

        self.figures = figs
        return figs

    def save(self, out_dir: Optional[str] = None) -> str:
        """Export all tables and figures to disk."""
        target_dir = out_dir or self.out_dir
        if not target_dir:
            raise ValueError("No out_dir specified to save outputs")
        if not self.figures:
            self.plot_all()

        if len(self.years) == 2:
            return save_outputs(target_dir, self.aligned, self.tables, self.figures, self.years[0], self.years[1])

        os.makedirs(target_dir, exist_ok=True)
        summary_xlsx = os.path.join(target_dir, f"lulc_summary_{self.years[0]}_{self.years[-1]}.xlsx")
        summary_sheets = {
            "info": (self.aligned["info"], False, 2),
            "area_summary": (self.aligned["area_summary"], False, 2),
            "area_timeseries": (self.tables["area_timeseries"], False, 2),
        }
        with pd.ExcelWriter(summary_xlsx, engine="openpyxl") as xw:
            for name, (df, keep_index, decimals) in summary_sheets.items():
                df.round(decimals).to_excel(xw, sheet_name=name, index=keep_index)
            for ws in xw.book.worksheets:
                for col in ws.columns:
                    width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                    ws.column_dimensions[col[0].column_letter].width = min(width + 2, 60)

        for y1, y2 in _comparison_pairs(self.years):
            prefix = f"{y1}_{y2}/"
            pair_figs = {k[len(prefix):]: v for k, v in self.figures.items() if k.startswith(prefix)}
            pair_figs_prefixed = {f"{prefix}{k}": v for k, v in pair_figs.items()}
            save_outputs(
                target_dir,
                self._get_pair_aligned(y1, y2),
                self._pair_tables(y1, y2),
                pair_figs_prefixed,
                y1,
                y2,
            )

        return summary_xlsx

    def run(self, focus_class_id: Any = None, out_dir: Optional[str] = None) -> Dict[str, Any]:
        """Execute the full multitemporal analysis end-to-end."""
        self.load_inputs()
        self.align()
        self.compute_spatial_transitions()
        self.plot_all(focus_class_id=focus_class_id)
        saved_path = None
        if out_dir or self.out_dir:
            saved_path = self.save(out_dir=out_dir)
        return dict(
            aligned=self.aligned,
            tables=self.tables,
            figures=self.figures,
            saved_path=saved_path
        )
