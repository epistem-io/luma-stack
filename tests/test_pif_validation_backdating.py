"""
Unit tests for Advisory PIF Historical Validation Backdating (Sujaswara et al., 2026).

All Earth Engine API calls are mocked so the suite runs offline without
requiring live EE credentials.
"""

from unittest.mock import MagicMock, patch
import geopandas as gpd
import pytest
from shapely.geometry import Point

from luma_ge.imagery_correction import PIF_Normalization
from luma_ge.multitemporal import MultitemporalAnalysis, PeriodConfig


def _chainable_img(name: str = "img") -> MagicMock:
    img = MagicMock(name=name)
    for fn in (
        "select",
        "toFloat",
        "toInt",
        "mask",
        "reduce",
        "And",
        "updateMask",
        "unmask",
        "max",
        "spectralDistance",
        "rename",
        "lte",
        "selfMask",
        "addBands",
    ):
        getattr(img, fn).return_value = img
    return img


def _chainable_fc(name: str = "fc") -> MagicMock:
    fc = MagicMock(name=name)
    fc.filter.return_value = fc
    fc.aggregate_histogram.return_value = MagicMock(name=f"{name}_hist")
    return fc


class TestPIFBackdateValidationSamples:
    @patch("luma_ge.imagery_correction.ee")
    @patch("luma_ge.imagery_correction.ensure_ee_initialized")
    def test_backdate_reuses_pif_mask_samples_with_geometries_and_summarizes_in_one_rpc(
        self, mock_init, mock_ee
    ):
        mock_ee.FeatureCollection = type("FakeFC", (), {})
        pif_mask = _chainable_img("pif_mask")
        dist_img = _chainable_img("dist_img")
        sampled_fc = _chainable_fc("sampled_fc")
        pif_mask.sampleRegions.return_value = sampled_fc

        summary_dict = MagicMock(name="summary_dict")
        summary_dict.getInfo.return_value = {
            "original_hist": {"1": 100, "2": 50},
            "candidate_hist": {"1": 100, "2": 50},
            "retained_hist": {"1": 75, "2": 10},
        }
        mock_ee.Dictionary.return_value = summary_dict

        pif = PIF_Normalization()
        pif.compute_pif_mask = MagicMock(return_value=(pif_mask, dist_img))

        ref_fc = _chainable_fc("ref_val_fc")
        ref_img = _chainable_img("ref_img")
        tgt_img = _chainable_img("tgt_img")
        geom = MagicMock(name="aoi_geom")

        res = pif.backdate_validation_samples(
            reference_validation=ref_fc,
            reference_image=ref_img,
            target_image=tgt_img,
            region=geom,
            class_property="class_id",
            bands=["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"],
            metric="sid",
            pif_percentile=10.0,
            scale=30,
            verbose=False,
        )

        # Reuses compute_pif_mask with target_image as source_image
        pif.compute_pif_mask.assert_called_once()
        ckw = pif.compute_pif_mask.call_args.kwargs
        assert ckw["source_image"] is tgt_img
        assert ckw["reference_image"] is ref_img
        assert ckw["metric"] == "sid"
        assert ckw["pif_percentile"] == 10.0

        # Preserves point geometries so Module 7 can sample classified maps
        pif_mask.sampleRegions.assert_called_once()
        skw = pif_mask.sampleRegions.call_args.kwargs
        assert skw["geometries"] is True
        assert skw["properties"] == ["class_id"]
        assert skw["scale"] == 30

        # Filters to _is_pif == 1
        mock_ee.Filter.eq.assert_called_with("_is_pif", 1)

        # Exactly 1 bundled getInfo() RPC for retention summary
        assert summary_dict.getInfo.call_count == 1
        summary = res["retention_summary"]
        assert summary["total_original"] == 150
        assert summary["total_candidate"] == 150
        assert summary["total_retained"] == 85
        assert summary["overall_retention_rate"] == round(85 / 150, 4)
        assert summary["per_class"][1] == {
            "original": 100,
            "candidate": 100,
            "retained": 75,
            "retention_rate": 0.75,
        }
        assert summary["per_class"][2]["retention_rate"] == 0.2

        # Advisory recommendation for fast-cycling plantations is always surfaced
        assert "Sujaswara et al." in res["advisory"]
        assert "plantations" in res["advisory"]
        assert res["validation_data"] is sampled_fc

    @patch("luma_ge.imagery_correction.ee")
    @patch("luma_ge.imagery_correction.ensure_ee_initialized")
    def test_stable_and_exclude_class_filters_and_mutual_exclusivity(self, mock_init, mock_ee):
        mock_ee.FeatureCollection = type("FakeFC", (), {})
        pif_mask = _chainable_img("pif_mask")
        dist_img = _chainable_img("dist_img")
        pif_mask.sampleRegions.return_value = _chainable_fc("sampled")

        pif = PIF_Normalization()
        pif.compute_pif_mask = MagicMock(return_value=(pif_mask, dist_img))

        ref_fc = _chainable_fc("ref_fc")

        with pytest.raises(ValueError, match="not both"):
            pif.backdate_validation_samples(
                reference_validation=ref_fc,
                reference_image=_chainable_img(),
                target_image=_chainable_img(),
                region=MagicMock(),
                stable_classes=[1, 2],
                exclude_classes=[3],
                compute_summary=False,
            )

        # stable_classes -> ee.Filter.inList
        res_stable = pif.backdate_validation_samples(
            reference_validation=ref_fc,
            reference_image=_chainable_img(),
            target_image=_chainable_img(),
            region=MagicMock(),
            stable_classes=[1, 5],
            compute_summary=False,
        )
        mock_ee.Filter.inList.assert_called_with("class_id", [1, 5])
        assert res_stable["stable_classes"] == [1, 5]
        assert res_stable["exclude_classes"] is None
        assert res_stable["retention_summary"] is None
        mock_ee.Dictionary.assert_not_called()

        # exclude_classes -> ee.Filter.inList(...).Not()
        in_list_filter = MagicMock(name="in_list_filter")
        mock_ee.Filter.inList.return_value = in_list_filter
        res_excl = pif.backdate_validation_samples(
            reference_validation=ref_fc,
            reference_image=_chainable_img(),
            target_image=_chainable_img(),
            region=MagicMock(),
            exclude_classes=[7, 8],
            compute_summary=False,
        )
        mock_ee.Filter.inList.assert_called_with("class_id", [7, 8])
        in_list_filter.Not.assert_called_once()
        assert res_excl["exclude_classes"] == [7, 8]

    @patch("luma_ge.input_utils.EE_converter")
    @patch("luma_ge.imagery_correction.ee")
    @patch("luma_ge.imagery_correction.ensure_ee_initialized")
    def test_accepts_geodataframe_points_and_rejects_empty_or_none(
        self, mock_init, mock_ee, mock_conv_cls
    ):
        mock_ee.FeatureCollection = type("FakeFC", (), {})
        converted_fc = _chainable_fc("converted_fc")
        mock_conv_cls.return_value.convert_roi_gdf.return_value = converted_fc

        pif_mask = _chainable_img("pif_mask")
        dist_img = _chainable_img("dist_img")
        pif_mask.sampleRegions.return_value = _chainable_fc("sampled")

        pif = PIF_Normalization()
        pif.compute_pif_mask = MagicMock(return_value=(pif_mask, dist_img))

        gdf = gpd.GeoDataFrame(
            {"class_id": [1, 2], "extra": ["a", "b"]},
            geometry=[Point(110.0, -7.0), Point(110.1, -7.1)],
            crs="EPSG:4326",
        )
        pif.backdate_validation_samples(
            reference_validation=gdf,
            reference_image=_chainable_img(),
            target_image=_chainable_img(),
            region=MagicMock(),
            compute_summary=False,
        )
        mock_conv_cls.return_value.convert_roi_gdf.assert_called_once()

        with pytest.raises(ValueError, match="must not be None"):
            pif.backdate_validation_samples(
                reference_validation=None,
                reference_image=_chainable_img(),
                target_image=_chainable_img(),
                region=MagicMock(),
                compute_summary=False,
            )

        empty_gdf = gpd.GeoDataFrame(columns=["class_id", "geometry"], geometry="geometry")
        with pytest.raises(ValueError, match="empty"):
            pif.backdate_validation_samples(
                reference_validation=empty_gdf,
                reference_image=_chainable_img(),
                target_image=_chainable_img(),
                region=MagicMock(),
                compute_summary=False,
            )


class TestMultitemporalAssessAccuracyPIFBackdate:
    def _make_mt(self) -> MultitemporalAnalysis:
        mt = MultitemporalAnalysis(
            aoi=MagicMock(name="aoi"),
            periods=[
                PeriodConfig(label="historical", start_date=2015, end_date=2015, sensor="L8_SR"),
                PeriodConfig(label="baseline", start_date=2024, end_date=2024, sensor="L9_SR"),
            ],
            reference_period="baseline",
            pif_metric="sid",
            pif_percentile=10.0,
        )
        mt.composites_result = {
            "composites": {
                "historical": _chainable_img("hist_comp"),
                "baseline": _chainable_img("base_comp"),
            },
            "common_bands": ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"],
        }
        mt.classification_result = {
            "maps": {
                "historical": _chainable_img("hist_map"),
                "baseline": _chainable_img("base_map"),
            }
        }
        return mt

    @patch("luma_ge.imagery_correction.PIF_Normalization")
    @patch("luma_ge.accuracy.thematic_accuracy")
    def test_default_pif_backdate_false_is_100_percent_unchanged(self, mock_taa_cls, mock_pif_cls):
        mt = self._make_mt()
        mock_taa = MagicMock()
        mock_taa.run_multitemporal_assessment.return_value = {
            "per_period": {"baseline": (True, {"overall_accuracy": 0.9})},
            "assessed_periods": ["baseline"],
            "skipped_periods": ["historical"],
        }
        mock_taa_cls.return_value = mock_taa

        val_dict = {"baseline": _chainable_fc("val_2024"), "historical": None}
        res = mt.assess_accuracy(validation_by_period=val_dict)

        mock_pif_cls.assert_not_called()
        assert "pif_backdate" not in res

    @patch("luma_ge.imagery_correction.PIF_Normalization")
    @patch("luma_ge.accuracy.thematic_accuracy")
    def test_pif_backdate_true_populates_missing_historical_validation_only(
        self, mock_taa_cls, mock_pif_cls
    ):
        mt = self._make_mt()
        backdated_fc = _chainable_fc("backdated_2015")
        mock_pif = MagicMock()
        mock_pif.backdate_validation_samples.return_value = {
            "validation_data": backdated_fc,
            "retention_summary": {"total_original": 100, "total_retained": 40},
            "advisory": PIF_Normalization.PIF_VALIDATION_ADVISORY,
        }
        mock_pif_cls.return_value = mock_pif

        mock_taa = MagicMock()
        mock_taa.run_multitemporal_assessment.return_value = {
            "per_period": {
                "historical": (True, {"overall_accuracy": 0.82}),
                "baseline": (True, {"overall_accuracy": 0.91}),
            },
            "assessed_periods": ["historical", "baseline"],
            "skipped_periods": [],
        }
        mock_taa_cls.return_value = mock_taa

        val_input = {"baseline": _chainable_fc("val_2024"), "historical": None}
        res = mt.assess_accuracy(
            validation_by_period=val_input,
            pif_backdate=True,
            pif_exclude_classes=[7],
        )

        # Caller's dict is never mutated
        assert val_input["historical"] is None

        # Backdated FC passed to thematic_accuracy for historical period
        mock_pif.backdate_validation_samples.assert_called_once()
        bkw = mock_pif.backdate_validation_samples.call_args.kwargs
        assert bkw["reference_image"] is mt.composites_result["composites"]["baseline"]
        assert bkw["target_image"] is mt.composites_result["composites"]["historical"]
        assert bkw["exclude_classes"] == [7]

        tkw = mock_taa.run_multitemporal_assessment.call_args.kwargs
        assert tkw["validation_by_period"]["historical"] is backdated_fc
        assert tkw["validation_by_period"]["baseline"] is val_input["baseline"]
        assert "historical" in res["pif_backdate"]
        assert "Sujaswara" in res["pif_backdate"]["historical"]["advisory"]

    @patch("luma_ge.imagery_correction.PIF_Normalization")
    @patch("luma_ge.accuracy.thematic_accuracy")
    def test_pif_backdate_does_not_overwrite_explicit_historical_ground_truth(
        self, mock_taa_cls, mock_pif_cls
    ):
        mt = self._make_mt()
        explicit_hist_val = _chainable_fc("explicit_2015")
        mock_taa_cls.return_value.run_multitemporal_assessment.return_value = {
            "per_period": {},
            "assessed_periods": ["historical", "baseline"],
            "skipped_periods": [],
        }

        res = mt.assess_accuracy(
            validation_by_period={
                "baseline": _chainable_fc("val_2024"),
                "historical": explicit_hist_val,
            },
            pif_backdate=True,
        )

        mock_pif_cls.return_value.backdate_validation_samples.assert_not_called()
        tkw = mock_taa_cls.return_value.run_multitemporal_assessment.call_args.kwargs
        assert tkw["validation_by_period"]["historical"] is explicit_hist_val
        assert res["pif_backdate"] == {}

    @patch("luma_ge.imagery_correction.PIF_Normalization")
    @patch("luma_ge.accuracy.thematic_accuracy")
    def test_pif_backdate_prefers_optical_composites_when_present(
        self, mock_taa_cls, mock_pif_cls
    ):
        mt = self._make_mt()
        opt_hist = _chainable_img("opt_hist")
        opt_base = _chainable_img("opt_base")
        mt.composites_result["optical_composites"] = {
            "historical": opt_hist,
            "baseline": opt_base,
        }
        mock_pif_cls.return_value.backdate_validation_samples.return_value = {
            "validation_data": _chainable_fc("bd"),
            "retention_summary": None,
            "advisory": PIF_Normalization.PIF_VALIDATION_ADVISORY,
        }
        mock_taa_cls.return_value.run_multitemporal_assessment.return_value = {
            "per_period": {},
            "assessed_periods": [],
            "skipped_periods": [],
        }

        mt.assess_accuracy(
            validation_by_period={"baseline": _chainable_fc("val_2024"), "historical": None},
            pif_backdate=True,
        )
        bkw = mock_pif_cls.return_value.backdate_validation_samples.call_args.kwargs
        assert bkw["reference_image"] is opt_base
        assert bkw["target_image"] is opt_hist
        assert bkw["bands"] is None
