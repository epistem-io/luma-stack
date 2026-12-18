"""Tests for the unified raster export function in luma_ge.comparison."""

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from luma_ge.comparison import export_map_raster, lulc_comparison


def _make_aligned_fixture():
    a1 = np.array([[1, 1, 2], [2, 1, 0]], dtype=np.int32)
    a2 = np.array([[1, 2, 2], [1, 1, 0]], dtype=np.int32)
    valid = np.array([[True, True, True], [True, True, False]], dtype=bool)
    grid = {
        "height": 2,
        "width": 3,
        "crs": CRS.from_epsg(32748),
        "transform": from_origin(500000.0, 9900000.0, 30.0, 30.0),
    }
    info = pd.DataFrame({"item": ["t1 year", "t2 year"], "value": [2015, 2025]})
    return {"a1": a1, "a2": a2, "valid": valid, "grid": grid, "info": info}


def test_export_map_raster_change_mode(tmp_path):
    aligned = _make_aligned_fixture()
    tif_path, legend_path = export_map_raster(
        str(tmp_path), "change_map_2015_2025", mode="change", aligned=aligned
    )

    with rasterio.open(tif_path) as dst:
        arr = dst.read(1)
        assert dst.nodata == 0
        assert dst.dtypes == ("uint8",)
        assert dst.crs == aligned["grid"]["crs"]

    expected = np.array([[1, 2, 1], [2, 1, 0]], dtype=np.uint8)
    np.testing.assert_array_equal(arr, expected)

    legend = pd.read_csv(legend_path)
    assert list(legend["code"]) == [1, 2]
    assert list(legend["label"]) == ["Unchanged", "Changed"]


def test_export_map_raster_class_mode(tmp_path):
    aligned = _make_aligned_fixture()
    tif_path, legend_path = export_map_raster(
        str(tmp_path), "class_map_1_2015_2025", mode="class", aligned=aligned, class_id=1
    )

    with rasterio.open(tif_path) as dst:
        arr = dst.read(1)
        assert dst.nodata == 0

    expected = np.array([[2, 4, 1], [3, 2, 0]], dtype=np.uint8)
    np.testing.assert_array_equal(arr, expected)

    legend = pd.read_csv(legend_path)
    assert list(legend["code"]) == [1, 2, 3, 4]
    assert list(legend["label"]) == ["Other classes", "No change", "Gain", "Loss"]


def test_export_map_raster_custom_mode(tmp_path):
    aligned = _make_aligned_fixture()
    cat = np.array([[2, 3, 1], [1, 2, 0]], dtype=np.uint8)
    colors = ["#ffffff", "#efefef", "#1b7837", "#d73027"]
    labels = ["Excluded", "Other transitions", "Stable Forest", "Forest Loss"]

    tif_path, legend_path = export_map_raster(
        str(tmp_path),
        "trajectory_map_2015_2025",
        mode="custom",
        cat=cat,
        grid=aligned["grid"],
        labels=labels,
        colors=colors,
    )

    with rasterio.open(tif_path) as dst:
        arr = dst.read(1)
        assert dst.nodata == 0

    np.testing.assert_array_equal(arr, cat)
    legend = pd.read_csv(legend_path)
    assert list(legend["code"]) == [1, 2, 3]
    assert list(legend["label"]) == ["Other transitions", "Stable Forest", "Forest Loss"]


def test_lulc_comparison_export_raster_unified(tmp_path):
    aligned = _make_aligned_fixture()
    lookup = pd.DataFrame({"id": [1, 2], "name": ["Forest", "Cropland"], "color": ["#1b7837", "#fdae61"]})
    change = lulc_comparison(
        maps={2015: "dummy1.tif", 2025: "dummy2.tif"},
        aoi_src="dummy_aoi.geojson",
        lookup_csv=lookup,
        out_dir=str(tmp_path),
    )
    change.lookup = lookup
    change.aligned = {
        "years": [2015, 2025],
        "arrays": {2015: aligned["a1"], 2025: aligned["a2"]},
        "valid_by_year": {2015: aligned["valid"], 2025: aligned["valid"]},
        "a1": aligned["a1"],
        "a2": aligned["a2"],
        "valid": aligned["valid"],
        "grid": aligned["grid"],
        "info": aligned["info"],
    }

    change_tif, _ = change.export_raster(mode="change")
    assert "change_map" in change_tif

    class_exports = change.export_raster(mode="class", class_id="all")
    assert set(class_exports.keys()) == {1, 2}

    cat = np.array([[2, 1, 1], [1, 2, 0]], dtype=np.uint8)
    traj_tif, _ = change.export_raster(
        mode="custom",
        cat=cat,
        labels=["Excluded", "Other", "Stable Forest"],
        colors=["#ffffff", "#efefef", "#1b7837"],
    )
    assert "trajectory_map" in traj_tif
