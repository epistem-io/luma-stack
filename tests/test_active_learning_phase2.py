"""Unit tests for Phase 2 Active Learning (candidate sample site suggestion)."""

from unittest.mock import MagicMock, patch
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

import luma_ge
from luma_ge.classification import (
    Generate_LULC,
    _haversine_distance_m,
    select_spaced_candidates,
)


def _assert_min_spacing(selected, min_distance_m: float):
    for i in range(len(selected)):
        for j in range(i + 1, len(selected)):
            d = _haversine_distance_m(
                selected[i]["lon"],
                selected[i]["lat"],
                np.array([selected[j]["lon"]]),
                np.array([selected[j]["lat"]]),
            )[0]
            assert d >= min_distance_m, f"Points {i} and {j} are only {d:.1f} m apart (< {min_distance_m} m)"


# ---------------------------------------------------------------------------
# 1. Pure-Python / NumPy greedy spacing & stratification tests
# ---------------------------------------------------------------------------

class TestSelectSpacedCandidates:
    def test_lazy_package_export_does_not_initialize_ee(self):
        assert luma_ge.select_spaced_candidates is select_spaced_candidates
        assert luma_ge.is_ee_initialized() is False

    def test_top_uncertainty_suppresses_clustered_neighbors(self):
        # At equator, 0.0001 deg ~ 11.1 m; 0.01 deg ~ 1113 m
        candidates = [
            {"lon": 110.0000, "lat": -7.0000, "confusion_score": 95.0, "predicted_class": 1, "runner_up_class": 2},
            {"lon": 110.0002, "lat": -7.0000, "confusion_score": 92.0, "predicted_class": 1, "runner_up_class": 2},  # ~22 m away -> suppressed
            {"lon": 110.0000, "lat": -7.0003, "confusion_score": 90.0, "predicted_class": 2, "runner_up_class": 1},  # ~33 m away -> suppressed
            {"lon": 110.0100, "lat": -7.0000, "confusion_score": 80.0, "predicted_class": 2, "runner_up_class": 3},  # ~1105 m away -> kept
            {"lon": 110.0200, "lat": -7.0000, "confusion_score": 70.0, "predicted_class": 3, "runner_up_class": 1},  # ~2210 m away -> kept
        ]
        orig_keys = [set(c.keys()) for c in candidates]

        selected = select_spaced_candidates(
            candidates,
            n_samples=5,
            min_distance_m=500.0,
            strategy="top_uncertainty",
        )
        assert len(selected) == 3
        assert [s["confusion_score"] for s in selected] == [95.0, 80.0, 70.0]
        assert [s["priority_rank"] for s in selected] == [1, 2, 3]
        _assert_min_spacing(selected, 500.0)
        # Input dicts are never mutated
        assert [set(c.keys()) for c in candidates] == orig_keys

    def test_stratified_uncertainty_balances_classes_and_backfills(self):
        # Class 1 has 5 very high confusion well-spaced points (95..99)
        # Class 2 has only 1 moderate confusion well-spaced point (72)
        # Class 3 has 3 moderate confusion well-spaced points (65..67)
        candidates = [
            {"lon": 110.00, "lat": -7.00, "confusion_score": 99.0, "predicted_class": 1},
            {"lon": 110.05, "lat": -7.00, "confusion_score": 98.0, "predicted_class": 1},
            {"lon": 110.10, "lat": -7.00, "confusion_score": 97.0, "predicted_class": 1},
            {"lon": 110.15, "lat": -7.00, "confusion_score": 96.0, "predicted_class": 1},
            {"lon": 110.20, "lat": -7.00, "confusion_score": 95.0, "predicted_class": 1},
            {"lon": 110.00, "lat": -7.05, "confusion_score": 72.0, "predicted_class": 2},
            {"lon": 110.00, "lat": -7.10, "confusion_score": 67.0, "predicted_class": 3},
            {"lon": 110.05, "lat": -7.10, "confusion_score": 66.0, "predicted_class": 3},
            {"lon": 110.10, "lat": -7.10, "confusion_score": 65.0, "predicted_class": 3},
        ]
        selected = select_spaced_candidates(
            candidates,
            n_samples=6,
            min_distance_m=500.0,
            strategy="stratified_uncertainty",
        )
        assert len(selected) == 6
        counts = pd.Series([s["predicted_class"] for s in selected]).value_counts().to_dict()
        assert counts == {1: 3, 2: 1, 3: 2}
        assert {s["predicted_class"] for s in selected[:3]} == {1, 2, 3}
        assert [s["confusion_score"] for s in selected if s["predicted_class"] == 1] == [99, 98, 97]
        _assert_min_spacing(selected, 500.0)

    @pytest.mark.parametrize("strategy", ["top_uncertainty", "stratified_uncertainty"])
    def test_equal_scores_use_seed_instead_of_geographic_order(self, strategy):
        pool = [dict(lon=110, lat=-8 + i / 100, predicted_class=1, confusion_score=99)
                for i in range(12)]
        def pick(items, seed):
            return select_spaced_candidates(items, n_samples=3, strategy=strategy, seed=seed)

        assert pick(pool, 0) == pick(pool[::-1], 0)
        assert len({pick(pool, seed)[0]["lat"] for seed in range(30)}) > 1
        pool[-1]["confusion_score"] += .0001
        assert pick(pool, 0)[0]["lat"] == pool[-1]["lat"]

    def test_small_budget_rotates_across_all_classes(self):
        pool = [dict(lon=110, lat=-8 + i / 100, predicted_class=i, confusion_score=99)
                for i in range(1, 12)]
        seen = set()
        for seed in range(30):
            selected = select_spaced_candidates(pool, n_samples=5, seed=seed)
            assert len({s["predicted_class"] for s in selected}) == 5
            seen.update(s["predicted_class"] for s in selected)
        assert seen == set(range(1, 12))

    def test_zero_spacing_empty_and_malformed_candidates(self):
        assert select_spaced_candidates([], n_samples=10, min_distance_m=300.0) == []

        candidates = [
            {"lon": float("nan"), "lat": -7.0, "confusion_score": 99.0, "predicted_class": 1},
            {"lon": 110.0, "lat": None, "confusion_score": 99.0, "predicted_class": 1},
            {"lon": 110.0, "lat": -7.0, "confusion_score": 80.0, "predicted_class": 1},
            {"lon": 110.0, "lat": -7.0, "confusion_score": 75.0, "predicted_class": 1},  # identical coords
        ]
        # min_distance_m=0 keeps both valid co-located candidates
        res = select_spaced_candidates(candidates, n_samples=5, min_distance_m=0.0, strategy="top_uncertainty")
        assert len(res) == 2
        assert [r["confusion_score"] for r in res] == [80.0, 75.0]

    def test_validation_errors(self):
        with pytest.raises(ValueError, match="n_samples"):
            select_spaced_candidates([], n_samples=0)
        with pytest.raises(ValueError, match="min_distance_m"):
            select_spaced_candidates([], min_distance_m=-10.0)
        with pytest.raises(ValueError, match="strategy"):
            select_spaced_candidates([], strategy="random")


# ---------------------------------------------------------------------------
# 2. Generate_LULC.suggest_sample_sites mocked-EE integration tests
# ---------------------------------------------------------------------------

def _make_chainable_mock():
    m = MagicMock()
    for method in (
        "select", "toFloat", "toInt", "rename", "addBands",
        "gte", "eq", "Or", "And", "mask", "updateMask",
    ):
        getattr(m, method).return_value = m
    return m


class TestSuggestSampleSites:
    EXPECTED_COLS = [
        "priority_rank",
        "predicted_class",
        "predicted_class_name",
        "runner_up_class",
        "runner_up_class_name",
        "confusion_score",
        "geometry",
    ]

    def _build_env(self, mock_ee, features):
        class _FakeFC:
            def geometry(self):
                return "aoi_geom"

        class _FakeImg:
            def __init__(self, inner):
                self._inner = inner

            def select(self, band):
                return self._inner

        mock_ee.FeatureCollection = MagicMock(side_effect=lambda feats=None: ("ee_fc", feats))
        # Allow isinstance(aoi, ee.FeatureCollection) check by attaching a real type when needed
        mock_ee.Image = _FakeImg

        inner = _make_chainable_mock()
        fc_payload = {"features": features} if features is not None else None
        inner.stratifiedSample.return_value.limit.return_value.getInfo.return_value = fc_payload
        inner.sample.return_value.getInfo.return_value = fc_payload
        inner.reduceRegion.return_value.values.return_value.size.return_value.gt.return_value = "has_val"
        inner.reduceRegion.return_value.values.return_value.get.return_value = "pct_val"

        mock_ee.Reducer.percentile.return_value = "pct_reducer"
        mock_ee.Algorithms.If.side_effect = lambda cond, t, f: t
        mock_ee.Algorithms.IsEqual.return_value = False
        mock_ee.Number.side_effect = lambda x: x
        mock_ee.Geometry.Point.side_effect = lambda coords: ("ee_pt", coords)
        mock_ee.Feature.side_effect = lambda geom, props: ("ee_feat", geom, props)

        return _FakeFC, _FakeImg(inner), inner

    @pytest.mark.parametrize("strategy", ["stratified_uncertainty", "top_uncertainty"])
    @pytest.mark.parametrize("origin", [620985, 621000])
    @patch("luma_ge.classification.ee")
    def test_preserve_exact_grid_for_threshold_and_sampling(self, mock_ee, strategy, origin):
        fc, image, inner = self._build_env(mock_ee, [])
        mock_ee.FeatureCollection = fc
        mock_ee.Projection = MagicMock
        mock_ee.Reducer.percentile.return_value = MagicMock()
        grid = MagicMock()
        grid.getInfo.return_value = {
            "crs": "EPSG:32751", "transform": [30, 0, origin, 0, -30, 9156115],
        }
        grid.nominalScale.return_value.getInfo.return_value = 30
        frame = Generate_LULC().suggest_sample_sites(
            image, image, "region", strategy=strategy, analysis_projection=grid,
        )
        reduction = inner.reduceRegion.call_args.kwargs
        assert reduction["reducer"] is mock_ee.Reducer.percentile.return_value.unweighted.return_value
        assert reduction["crs"] is grid
        assert reduction["bestEffort"] is False
        sampler = inner.sample if strategy == "top_uncertainty" else inner.stratifiedSample
        assert sampler.call_args.kwargs["projection"] is grid
        assert "scale" not in sampler.call_args.kwargs
        assert "scale" not in reduction
        assert frame.attrs["analysis_grid"] == grid.getInfo.return_value

    @patch("luma_ge.classification.ee")
    def test_reference_filters_and_shortfall(self, mock_ee):
        features = [{"geometry": {"coordinates": [110, -7]},
                     "properties": {"predicted_class": 1, "confusion_score": 98}}]
        fc, image, inner = self._build_env(mock_ee, features)
        mock_ee.FeatureCollection = fc
        train, test = fc(), fc()
        ge = Generate_LULC()
        with patch.object(ge, "_exclude_sites", side_effect=lambda m, *_: m) as exclude:
            df = ge.suggest_sample_sites(
                image, image, "region", n_samples=3, confusion_threshold=70,
                target_classes=[1, 2], existing_training_sites=train, validation_sites=test,
                min_distance_training_m=100, min_distance_validation_m=500,
            )
        assert [c.args[1:] for c in exclude.call_args_list] == [(train, 100, True), (test, 500, True)]
        inner.stratifiedSample.assert_called_once()
        assert df.attrs["sampling_report"] == {
            "requested": 3, "selected": 1, "shortfall": 2, "missing_target_classes": [2],
        }

    @patch("luma_ge.classification.ee")
    def test_missing_reference_geometry_and_invalid_radius(self, mock_ee):
        fc, image, _ = self._build_env(mock_ee, [])
        mock_ee.FeatureCollection = fc
        ge = Generate_LULC()
        for radius in (-1, float("nan"), float("inf"), 100):
            with pytest.raises(ValueError, match="validation_sites"):
                ge.suggest_sample_sites(image, image, "region", min_distance_validation_m=radius)
        mock_ee.List.return_value.getInfo.return_value = [2, 1]
        with pytest.raises(ValueError, match="keep_geometries"):
            ge._exclude_sites(image, MagicMock(), 0, True)

    @patch("luma_ge.classification.ee")
    def test_zero_radius_still_excludes_occupied_pixels(self, mock_ee):
        mask, sites = MagicMock(), MagicMock()
        mock_ee.List.return_value.getInfo.return_value = [1, 1]
        Generate_LULC._exclude_sites(mask, sites, 0, True)
        mock_ee.Image.constant.return_value.byte.return_value.paint.assert_called_once_with(sites, 1)
        sites.distance.assert_not_called()
        Generate_LULC._exclude_sites(mask, sites, 100, False)
        sites.distance.assert_called_once_with(searchRadius=100, maxError=0.1)
        sites.distance.return_value.lt.return_value.unmask.assert_called_once_with(0)

    @patch("luma_ge.classification.ee")
    def test_stratified_with_threshold_runner_up_and_scheme_names(self, mock_ee):
        features = [
            {"geometry": {"coordinates": [110.0000, -7.0000]}, "properties": {"predicted_class": 1, "runner_up_class": 2, "confusion_score": 92.4}},
            {"geometry": {"coordinates": [110.0001, -7.0000]}, "properties": {"predicted_class": 1, "runner_up_class": 2, "confusion_score": 90.0}},  # clustered -> dropped
            {"geometry": {"coordinates": [110.0200, -7.0000]}, "properties": {"predicted_class": 2, "runner_up_class": 1, "confusion_score": 78.1}},
            {"geometry": {"coordinates": [110.0400, -7.0000]}, "properties": {"predicted_class": 1, "runner_up_class": 3, "confusion_score": 85.0}},
        ]
        _, img, inner = self._build_env(mock_ee, features)

        # Keep isinstance(aoi, ee.FeatureCollection) true via a subclass wrapper
        class _FakeAOIFC:
            def geometry(self):
                return "aoi_geom"

        mock_ee.FeatureCollection = _FakeAOIFC

        scheme_df = pd.DataFrame([
            {"ID": 1, "Class Name": "Forest"},
            {"ID": 2, "Class Name": "Shrubland"},
            {"ID": 3, "Class Name": "Cropland"},
        ])

        lulc = Generate_LULC()
        gdf = lulc.suggest_sample_sites(
            uncertainty_img=img,
            classification_img=img,
            runner_up_img=img,
            aoi=_FakeAOIFC(),
            scale=30,
            n_samples=3,
            min_distance_m=500.0,
            strategy="stratified_uncertainty",
            confusion_threshold=60.0,
            class_names=scheme_df,
            seed=42,
        )

        # Explicit confusion_threshold skips percentile reduceRegion
        inner.reduceRegion.assert_not_called()
        inner.gte.assert_called_with(60.0)
        inner.stratifiedSample.assert_called_once()
        strat_kwargs = inner.stratifiedSample.call_args.kwargs
        assert strat_kwargs["classBand"] == "predicted_class"
        assert strat_kwargs["region"] == "aoi_geom"
        assert strat_kwargs["geometries"] is True
        assert strat_kwargs["dropNulls"] is True
        assert strat_kwargs["seed"] == 42

        assert isinstance(gdf, gpd.GeoDataFrame)
        assert gdf.crs.to_string() == "EPSG:4326"
        assert list(gdf.columns) == self.EXPECTED_COLS
        assert len(gdf) == 3
        assert set(gdf.iloc[:2]["predicted_class_name"]) == {"Forest", "Shrubland"}
        by_score = gdf.sort_values("confusion_score", ascending=False)
        assert by_score["predicted_class_name"].tolist() == ["Forest", "Forest", "Shrubland"]
        assert by_score["runner_up_class_name"].tolist() == ["Shrubland", "Cropland", "Forest"]
        assert by_score["confusion_score"].tolist() == [92.4, 85.0, 78.1]
        assert gdf["priority_rank"].tolist() == [1, 2, 3]

    @patch("luma_ge.classification.ee")
    def test_top_uncertainty_uses_quantile_and_sample_without_runner_up(self, mock_ee):
        features = [
            {"geometry": {"coordinates": [110.00, -7.00]}, "properties": {"predicted_class": 1, "confusion_score": 88.0}},
            {"geometry": {"coordinates": [110.05, -7.00]}, "properties": {"predicted_class": 2, "confusion_score": 94.0}},
        ]
        _, img, inner = self._build_env(mock_ee, features)

        # Use a callable class for FeatureCollection so isinstance and return_ee both work
        class _FakeFC:
            def __init__(self, feats):
                self.feats = feats

        mock_ee.FeatureCollection = _FakeFC

        lulc = Generate_LULC()
        gdf, ee_fc = lulc.suggest_sample_sites(
            uncertainty_img=img,
            classification_img=img,
            aoi="plain_geom",
            scale=30,
            n_samples=2,
            min_distance_m=300.0,
            strategy="top_uncertainty",
            uncertainty_quantile=0.85,
            runner_up_img=None,
            return_ee=True,
        )

        mock_ee.Reducer.percentile.assert_called_once_with([85.0])
        inner.reduceRegion.assert_called_once()
        inner.sample.assert_called_once()
        inner.stratifiedSample.assert_not_called()

        assert list(gdf.columns) == self.EXPECTED_COLS
        assert gdf["confusion_score"].tolist() == [94.0, 88.0]
        assert gdf["runner_up_class"].isna().all()
        assert gdf["runner_up_class_name"].isna().all()
        assert isinstance(ee_fc, _FakeFC)
        assert len(ee_fc.feats) == 2

    @patch("luma_ge.classification.ee")
    def test_empty_result_and_empty_target_classes_preserve_schema(self, mock_ee):
        _, img, inner = self._build_env(mock_ee, features=[])

        class _FakeFC:
            def __init__(self, feats):
                self.feats = feats

        mock_ee.FeatureCollection = _FakeFC
        lulc = Generate_LULC()

        # 1. No pixels above threshold
        empty_gdf, empty_fc = lulc.suggest_sample_sites(
            uncertainty_img=img,
            classification_img=img,
            aoi="geom",
            confusion_threshold=99.0,
            return_ee=True,
        )
        assert isinstance(empty_gdf, gpd.GeoDataFrame)
        assert empty_gdf.attrs["sampling_report"]["shortfall"] == 30
        assert empty_gdf.empty
        assert list(empty_gdf.columns) == self.EXPECTED_COLS
        assert empty_gdf.crs.to_string() == "EPSG:4326"
        assert empty_fc.feats == []

        # 2. target_classes=[] returns early with zero EE sampling calls
        inner.stratifiedSample.reset_mock()
        empty_target = lulc.suggest_sample_sites(
            uncertainty_img=img,
            classification_img=img,
            aoi="geom",
            target_classes=[],
        )
        assert empty_target.empty
        inner.stratifiedSample.assert_not_called()

    @patch("luma_ge.classification.ee")
    def test_target_classes_mask_and_validation_errors(self, mock_ee):
        _, img, inner = self._build_env(mock_ee, features=[])
        mock_ee.FeatureCollection = type("FC", (), {})
        lulc = Generate_LULC()

        lulc.suggest_sample_sites(
            uncertainty_img=img,
            classification_img=img,
            aoi="geom",
            target_classes=[2, 4],
            confusion_threshold=50.0,
        )
        assert inner.eq.call_count == 2
        inner.Or.assert_called_once()
        inner.And.assert_called_once()

        with pytest.raises(ValueError, match="uncertainty_img"):
            lulc.suggest_sample_sites("bad", img, "geom")
        with pytest.raises(ValueError, match="classification_img"):
            lulc.suggest_sample_sites(img, "bad", "geom")
        with pytest.raises(ValueError, match="runner_up_img"):
            lulc.suggest_sample_sites(img, img, "geom", runner_up_img="bad")
        with pytest.raises(ValueError, match="scale"):
            lulc.suggest_sample_sites(img, img, "geom", scale=0)
        with pytest.raises(ValueError, match="n_samples"):
            lulc.suggest_sample_sites(img, img, "geom", n_samples=-1)
        with pytest.raises(ValueError, match="uncertainty_quantile"):
            lulc.suggest_sample_sites(img, img, "geom", uncertainty_quantile=1.0)
        with pytest.raises(ValueError, match="min_distance_m"):
            lulc.suggest_sample_sites(img, img, "geom", min_distance_m=-5.0)
