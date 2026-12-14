"""Unit tests for High Severity fixes in luma_ge.sample_data (Module 3)."""

from unittest.mock import MagicMock, patch
import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, box

from luma_ge.sample_data import (
    SyncTrainData,
    SplitTrainData,
    _aoi_to_ee_geometry,
)


def _make_scheme_df():
    return pd.DataFrame(
        [
            {"ID": 1, "Class Name": "Forest", "Color Code": "#006400"},
            {"ID": 2, "Class Name": "Cropland", "Color Code": "#FFFF00"},
        ]
    )


class TestShapefileLoadingAndAOI:
    def test_shapefile_reprojects_projected_crs_instead_of_overwriting(self, tmp_path):
        # Create points in UTM 48S (EPSG:32748) around Jakarta (~106.8, -6.2)
        gdf_4326 = gpd.GeoDataFrame(
            {"kelas": [1, 2], "geometry": [Point(106.8, -6.2), Point(106.85, -6.25)]},
            crs="EPSG:4326",
        )
        gdf_utm = gdf_4326.to_crs("EPSG:32748")
        shp_path = tmp_path / "train_utm.shp"
        gdf_utm.to_file(shp_path)

        res = SyncTrainData.LoadTrainData(
            landcover_df=_make_scheme_df(),
            aoi_geometry=None,
            training_shp_path=str(shp_path),
        )

        loaded = res["training_data"]
        assert loaded is not None
        assert len(loaded) == 2
        assert str(loaded.crs).upper() == "EPSG:4326"
        # Coordinates must be in degrees (~106.8, -6.2), not UTM meters (~700000, ~9314000)
        assert all(106.0 < pt.x < 107.5 for pt in loaded.geometry)
        assert all(-7.0 < pt.y < -5.5 for pt in loaded.geometry)

    def test_shapefile_applies_multipolygon_aoi_filter(self, tmp_path):
        gdf = gpd.GeoDataFrame(
            {
                "kelas": [1, 2, 1],
                "geometry": [
                    Point(106.1, -6.1),  # inside AOI polygon 1
                    Point(107.1, -6.1),  # inside AOI polygon 2
                    Point(110.0, -7.0),  # outside both AOI polygons
                ],
            },
            crs="EPSG:4326",
        )
        shp_path = tmp_path / "train_aoi.shp"
        gdf.to_file(shp_path)

        # Multi-row GeoDataFrame AOI (2 separate polygons)
        aoi_gdf = gpd.GeoDataFrame(
            {"name": ["poly1", "poly2"]},
            geometry=[box(106.0, -6.2, 106.2, -6.0), box(107.0, -6.2, 107.2, -6.0)],
            crs="EPSG:4326",
        )

        res = SyncTrainData.LoadTrainData(
            landcover_df=_make_scheme_df(),
            aoi_geometry=aoi_gdf,
            training_shp_path=str(shp_path),
        )

        loaded = res["training_data"]
        assert len(loaded) == 2
        assert res["aoi_geometry"] is aoi_gdf
        assert res["validation_results"]["total_points"] == 3
        assert res["validation_results"]["valid_points"] == 2


class TestEarthEngineAOIAndEmptyHandling:
    def test_ee_aoi_filter_zero_features_does_not_reload_unfiltered(self):
        fc_unfiltered = MagicMock(name="fc_unfiltered")
        fc_filtered = MagicMock(name="fc_filtered")
        fc_unfiltered.size.return_value.getInfo.return_value = 10
        fc_unfiltered.filterBounds.return_value = fc_filtered
        fc_filtered.size.return_value.getInfo.return_value = 0

        aoi_gdf = gpd.GeoDataFrame(
            {"name": ["a"]},
            geometry=[box(106.0, -6.2, 106.2, -6.0)],
            crs="EPSG:4326",
        )

        with patch("luma_ge.sample_data.ensure_ee_initialized") as mock_ee_init, patch(
            "luma_ge.sample_data.ee.FeatureCollection", return_value=fc_unfiltered
        ) as mock_fc_cls, patch(
            "luma_ge.sample_data.ee.Geometry", return_value=MagicMock(name="ee_geom")
        ):
            res = SyncTrainData.LoadTrainData(
                landcover_df=_make_scheme_df(),
                aoi_geometry=aoi_gdf,
                training_ee_path="users/test/asset",
            )

        mock_ee_init.assert_called_once()
        # Should only instantiate FeatureCollection once (no reload of unfiltered dataset)
        assert mock_fc_cls.call_count == 1
        assert len(res["training_data"]) == 0
        assert "No training data found in AOI" in res["validation_results"]["warnings"]

    def test_shapefile_load_does_not_trigger_ee_init(self, tmp_path):
        gdf = gpd.GeoDataFrame(
            {"kelas": [1, 2], "geometry": [Point(106.1, -6.1), Point(106.2, -6.2)]},
            crs="EPSG:4326",
        )
        shp_path = tmp_path / "offline.shp"
        gdf.to_file(shp_path)

        with patch("luma_ge.sample_data.ensure_ee_initialized") as mock_ee_init:
            res = SyncTrainData.LoadTrainData(
                landcover_df=_make_scheme_df(),
                aoi_geometry=None,
                training_shp_path=str(shp_path),
            )

        mock_ee_init.assert_not_called()
        assert len(res["training_data"]) == 2

    def test_aoi_to_ee_geometry_unions_all_polygons_and_reprojects(self):
        aoi_utm = gpd.GeoDataFrame(
            {"name": ["p1", "p2"]},
            geometry=[box(106.0, -6.2, 106.2, -6.0), box(107.0, -6.2, 107.2, -6.0)],
            crs="EPSG:4326",
        ).to_crs("EPSG:32748")

        captured = {}

        def _fake_ee_geom(geo_interface):
            captured["geo"] = geo_interface
            return MagicMock(name="ee_geom")

        with patch("luma_ge.sample_data.ee.Geometry", side_effect=_fake_ee_geom):
            _aoi_to_ee_geometry(aoi_utm)

        assert captured["geo"]["type"] == "MultiPolygon"
        assert len(captured["geo"]["coordinates"]) == 2

    def test_multitemporal_empty_ee_fc_does_not_call_first(self):
        class EmptyFakeFC:
            def __init__(self, *args, **kwargs):
                pass

            def filterBounds(self, geom):
                return self

            def size(self):
                return MagicMock(getInfo=MagicMock(return_value=0))

            def first(self):
                raise AssertionError("first() must not be called on an empty FeatureCollection")

            def filter(self, *args, **kwargs):
                return self

            def aggregate_array(self, prop):
                return MagicMock(distinct=MagicMock(return_value=MagicMock(getInfo=MagicMock(return_value=[]))))

            def aggregate_histogram(self, prop):
                return MagicMock(getInfo=MagicMock(return_value={}))

        fc = EmptyFakeFC()
        with patch("luma_ge.sample_data.ee.FeatureCollection", EmptyFakeFC), patch(
            "luma_ge.sample_data.ee.Filter"
        ):
            res = SyncTrainData.LoadMultitemporalTrainData(
                training_sources={"historical": None, "baseline": fc},
                landcover_df=_make_scheme_df(),
                period_order=["historical", "baseline"],
                reference_period="baseline",
                class_field="class_id",
            )

        assert res["mode"] == "model_transfer"
        assert res["validation_summary"]["baseline"]["total_points"] == 0
        assert "No training data found in AOI" in res["validation_summary"]["baseline"]["warnings"]

    def test_multitemporal_bad_shapefile_raises_instead_of_silent_none(self):
        with pytest.raises(Exception):
            SyncTrainData.LoadMultitemporalTrainData(
                training_sources={"historical": None, "baseline": "/nonexistent/path/missing.shp"},
                landcover_df=_make_scheme_df(),
                period_order=["historical", "baseline"],
                reference_period="baseline",
            )

    def test_load_train_data_default_preserves_legacy_error_dict(self):
        res = SyncTrainData.LoadTrainData(
            landcover_df=_make_scheme_df(),
            aoi_geometry=None,
            training_shp_path="/nonexistent/path/missing.shp",
        )
        assert res["training_data"] is None
        assert len(res["validation_results"]["warnings"]) == 1


class TestSplitTrainDataFallback:
    def test_split_with_singleton_class_falls_back_to_unstratified(self):
        # Class 3 has only 1 sample -> stratify would raise ValueError
        gdf = gpd.GeoDataFrame(
            {
                "kelas": [1, 1, 1, 1, 2, 2, 2, 2, 3],
                "geometry": [Point(106.0 + i * 0.01, -6.1) for i in range(9)],
            },
            crs="EPSG:4326",
        )

        train_split, val_split = SplitTrainData.SplitProcess(gdf, TrainSplitPct=0.7, random_state=42)
        assert len(train_split) > 0
        assert len(val_split) > 0
        assert len(train_split) + len(val_split) == len(gdf)
