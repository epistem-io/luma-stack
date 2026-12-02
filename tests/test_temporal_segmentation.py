"""
Unit tests for Module 1 Opt-In Temporal Segmentation (LandTrendr FTV).

All Earth Engine API calls are mocked so the suite runs offline in CI without
requiring EE authentication.
"""

from unittest.mock import MagicMock, patch
import pytest

from luma_ge.temporal_segmentation import (
    DEFAULT_LANDTRENDR_PARAMS,
    LT_OPTICAL_BANDS,
    LandTrendr_fit,
    _compute_inverted_driver_band,
    _sensors_for_landsat_year,
)
from luma_ge.multitemporal import MultitemporalAnalysis, PeriodConfig


def _chainable_image(name: str = "img") -> MagicMock:
    img = MagicMock(name=name)
    for method in (
        "select",
        "toFloat",
        "clip",
        "set",
        "rename",
        "multiply",
        "add",
        "subtract",
        "divide",
        "where",
        "eq",
        "lte",
        "gte",
        "max",
        "min",
        "unmask",
        "updateMask",
        "normalizedDifference",
        "arraySlice",
        "arrayProject",
        "arrayMask",
        "arrayGet",
        "toArray",
        "arrayRepeat",
        "arrayLength",
    ):
        getattr(img, method).return_value = img
    return img


class TestWindowValidationAndSensorRouting:
    def test_validate_window_auto_pads_short_span_to_min_6_years(self):
        comp = LandTrendr_fit()

        # 2022..2025 is 4 years -> pads backward 2 years to 2020..2025 (6 years)
        res = comp.validate_and_resolve_window(
            periods=[
                PeriodConfig(label="historical", start_date=2022, end_date=2022, sensor="L8_SR"),
                PeriodConfig(label="baseline", start_date=2025, end_date=2025, sensor="L9_SR"),
            ],
            min_years=6,
            max_allowed_year=2026,
        )
        assert res["compatible"] is True
        assert res["sensor_mode"] == "landsat_harmonized"
        assert res["padded"] is True
        assert res["years"] == [2020, 2021, 2022, 2023, 2024, 2025]
        assert res["target_year_by_period"] == {"historical": 2022, "baseline": 2025}

        # 1984..1986 hits 1984 Landsat SR floor -> pads forward to 1984..1989 (6 years)
        res_early = comp.validate_and_resolve_window(
            periods=[
                PeriodConfig(label="historical", start_date=1984, end_date=1984, sensor="L5_SR"),
                PeriodConfig(label="baseline", start_date=1986, end_date=1986, sensor="L5_SR"),
            ],
            min_years=6,
            max_allowed_year=2026,
        )
        assert res_early["compatible"] is True
        assert res_early["sensor_mode"] == "landsat_harmonized"
        assert res_early["years"] == [1984, 1985, 1986, 1987, 1988, 1989]

    def test_validate_window_rejects_sentinel2_10m_and_mss_gracefully(self):
        comp = LandTrendr_fit()

        res_s2 = comp.validate_and_resolve_window(
            periods=[
                PeriodConfig(label="historical", start_date=2018, end_date=2018, sensor="S2_SR"),
                PeriodConfig(label="baseline", start_date=2025, end_date=2025, sensor="S2_SR"),
            ],
        )
        assert res_s2["compatible"] is False
        assert "S2_SR" in res_s2["reason"]
        assert res_s2["unsupported_sensors"] == {"historical": "S2_SR", "baseline": "S2_SR"}

        res_mss = comp.validate_and_resolve_window(
            periods=[
                PeriodConfig(label="historical", start_date=1978, end_date=1978, sensor="L2_RAW"),
                PeriodConfig(label="baseline", start_date=2025, end_date=2025, sensor="L8_SR"),
            ],
        )
        assert res_mss["compatible"] is False
        assert res_mss["unsupported_sensors"] == {"historical": "L2_RAW"}

    def test_seasonal_window_extraction_preserves_custom_mmdd_across_years(self):
        comp = LandTrendr_fit()
        res = comp.validate_and_resolve_window(
            periods=[
                PeriodConfig(label="historical", start_date="2010-05-01", end_date="2010-10-31", sensor="L5_SR"),
                PeriodConfig(label="baseline", start_date="2024-05-01", end_date="2024-10-31", sensor="L8_SR"),
            ],
            reference_period="baseline",
        )
        assert res["compatible"] is True
        assert res["sensor_mode"] == "landsat_harmonized"
        assert res["seasonal_window"] == ("05-01", "10-31")
        assert res["years"][0] == 2010 and res["years"][-1] == 2024

    def test_per_year_sensor_routing_avoids_l7_after_2012(self):
        assert _sensors_for_landsat_year(1990) == ["L4_SR", "L5_SR"]
        assert _sensors_for_landsat_year(2005) == ["L5_SR", "L7_SR"]
        assert _sensors_for_landsat_year(2012) == ["L7_SR"]
        assert _sensors_for_landsat_year(2016) == ["L8_SR"]
        assert _sensors_for_landsat_year(2024) == ["L8_SR", "L9_SR"]


class TestLandTrendrExecutionAndExtraction:
    def test_driver_index_is_inverted_for_landtrendr_disturbance_convention(self):
        img = _chainable_image("annual")
        _compute_inverted_driver_band(img, "NBR")
        img.normalizedDifference.assert_called_with(["NIR", "SWIR2"])
        img.multiply.assert_called_with(-1.0)
        img.rename.assert_called_with("lt_driver")

        _compute_inverted_driver_band(img, "NDVI")
        img.normalizedDifference.assert_called_with(["NIR", "RED"])

        _compute_inverted_driver_band(img, "NDMI")
        img.normalizedDifference.assert_called_with(["NIR", "SWIR1"])

        with pytest.raises(ValueError, match="Unsupported driver_index"):
            _compute_inverted_driver_band(img, "BAD_INDEX")

    @patch("luma_ge.temporal_segmentation.ee")
    def test_extract_fitted_composites_interpolates_vertices_and_unmasks_gaps(self, mock_ee):
        lt_img = _chainable_image("lt_result")
        const_img = _chainable_image("const")
        cat_img = _chainable_image("fitted_cat")
        mock_ee.Image.constant.return_value = const_img
        mock_ee.Image.cat.return_value = cat_img
        mock_ee.FeatureCollection = type("FakeFC", (), {})

        raw_2015 = _chainable_image("raw_2015")
        aoi_geom = MagicMock(name="aoi_geom")

        comp = LandTrendr_fit()
        out = comp.extract_fitted_composites(
            lt_result=lt_img,
            years=list(range(2015, 2026)),
            target_year_by_period={"historical": 2015, "baseline": 2025},
            raw_composites_by_year={2015: raw_2015},
            bands=LT_OPTICAL_BANDS,
            aoi=aoi_geom,
        )

        assert set(out.keys()) == {"historical", "baseline"}
        # Selected LandTrendr + all 6 <band>_fit bands
        selected_calls = [c.args[0] for c in lt_img.select.call_args_list]
        for b in LT_OPTICAL_BANDS:
            assert f"{b}_fit" in selected_calls
        # Fallback unmasking called for 2015 where raw_2015 was provided
        cat_img.unmask.assert_called()
        cat_img.clip.assert_called_with(aoi_geom)

    @patch("luma_ge.temporal_segmentation.ensure_ee_initialized")
    def test_precomputed_lt_image_asset_skips_annual_collection_build(self, mock_init):
        comp = LandTrendr_fit()
        comp.build_annual_collection = MagicMock()
        comp.run_landtrendr = MagicMock()
        comp.extract_fitted_composites = MagicMock(
            return_value={"historical": "img_2015", "baseline": "img_2025"}
        )

        precomputed_asset = MagicMock(name="precomputed_lt_asset")
        res = comp.generate_multitemporal_composites(
            aoi=MagicMock(),
            periods=[
                PeriodConfig(label="historical", start_date=2015, end_date=2015, sensor="L8_SR"),
                PeriodConfig(label="baseline", start_date=2025, end_date=2025, sensor="L9_SR"),
            ],
            lt_image=precomputed_asset,
            verbose=False,
        )

        comp.build_annual_collection.assert_not_called()
        comp.run_landtrendr.assert_not_called()
        assert res["histogram_matched"] is False
        assert res["common_bands"] == LT_OPTICAL_BANDS
        assert res["temporal_segmentation"]["used_precomputed_asset"] is True
        assert res["temporal_segmentation"]["lt_result"] is precomputed_asset


class TestMultitemporalAnalysisIntegrationAndLazyImport:
    @patch("luma_ge.data_acquisition.final_Image")
    @patch("luma_ge.data_acquisition.Reflectance_Data")
    @patch("luma_ge.multitemporal.ensure_ee_initialized")
    def test_opt_in_true_uses_landtrendr_and_populates_sar_dates(
        self, mock_init, mock_rd_cls, mock_fi_cls
    ):
        mock_fi = MagicMock()
        mock_fi.get_landtrendr_composites.return_value = {
            "composites": {"historical": "lt_2015", "baseline": "lt_2025"},
            "raw_composites": {},
            "metadata": {"historical": {"method": "landtrendr_ftv"}, "baseline": {"method": "landtrendr_ftv"}},
            "coverage": {"historical": None, "baseline": None},
            "common_bands": LT_OPTICAL_BANDS,
            "reference_period": "baseline",
            "period_order": ["historical", "baseline"],
            "histogram_matched": False,
            "temporal_segmentation": {"method": "landtrendr_ftv"},
        }
        mock_fi_cls.return_value = mock_fi

        mt = MultitemporalAnalysis(
            aoi=MagicMock(),
            periods=[
                PeriodConfig(label="historical", start_date=2015, end_date=2015, sensor="L8_SR"),
                PeriodConfig(label="baseline", start_date=2025, end_date=2025, sensor="L9_SR"),
            ],
            temporal_segmentation=True,
            segmentation_driver_index="NDVI",
        )
        out = mt.acquire_imagery(verbose=False)

        mock_fi.get_landtrendr_composites.assert_called_once()
        mock_fi.get_multitemporal_composites.assert_not_called()
        mock_rd_cls.assert_not_called()
        assert out["composites"]["histogram_matched"] is False
        assert mt.optical_data["periods"]["historical"]["start_date"] == "2015-01-01"
        assert mt.optical_data["periods"]["baseline"]["end_date"] == "2025-12-31"

    @patch("luma_ge.data_acquisition.final_Image")
    @patch("luma_ge.data_acquisition.Reflectance_Data")
    @patch("luma_ge.multitemporal.ensure_ee_initialized")
    def test_unsupported_sensor_falls_back_to_median_with_warning(
        self, mock_init, mock_rd_cls, mock_fi_cls, caplog
    ):
        mock_rd = MagicMock()
        mock_rd.get_multitemporal_optical_data.return_value = {
            "periods": {"historical": {}, "baseline": {}},
            "period_order": ["historical", "baseline"],
        }
        mock_rd_cls.return_value = mock_rd

        mock_fi = MagicMock()
        mock_fi.get_multitemporal_composites.return_value = {
            "composites": {"historical": "med_1", "baseline": "med_2"},
            "common_bands": ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"],
            "histogram_matched": True,
        }
        mock_fi_cls.return_value = mock_fi

        mt = MultitemporalAnalysis(
            aoi=MagicMock(),
            periods=[
                PeriodConfig(label="historical", start_date=2018, end_date=2018, sensor="S2_SR"),
                PeriodConfig(label="baseline", start_date=2025, end_date=2025, sensor="S2_SR"),
            ],
            temporal_segmentation=True,
        )
        with caplog.at_level("WARNING"):
            mt.acquire_imagery(verbose=False)

        mock_fi.get_landtrendr_composites.assert_not_called()
        mock_fi.get_multitemporal_composites.assert_called_once()
        assert any("Falling back to standard median compositing" in r.message for r in caplog.records)

    def test_lazy_export_in_package_init(self):
        import luma_ge
        assert hasattr(luma_ge, "LandTrendr_fit")
        assert luma_ge.LandTrendr_fit is LandTrendr_fit


class TestPixelTrajectoryDiagnostics:
    YEARS = [2015, 2016, 2017, 2018, 2019, 2020]

    def _mock_lt_result(self):
        # LandTrendr rows: years, original (-NBR), fitted (-NBR), is_vertex
        lt_arr = [
            [2015, 2016, 2017, 2018, 2019, 2020],
            [-0.60, -0.58, -0.20, -0.35, -0.45, -0.55],
            [-0.59, -0.59, -0.20, -0.33, -0.44, -0.55],
            [1, 0, 1, 0, 0, 1],
        ]
        lt = MagicMock(name="lt_result")
        lt.select.return_value.reduceRegion.return_value.getInfo.return_value = {
            "LandTrendr": lt_arr,
            "SWIR1_fit": [0.15, 0.15, 0.30, 0.25, 0.20, 0.16],
        }
        return lt

    def _mock_annual_collection(self):
        import datetime as dt

        def ms(y):
            return dt.datetime(y, 7, 1, tzinfo=dt.timezone.utc).timestamp() * 1000

        rows = [["id", "longitude", "latitude", "time", "SWIR1"]]
        vals = [0.14, 0.16, 0.31, None, 0.21, 0.15]
        for y, v in zip(self.YEARS, vals):
            rows.append([str(y), 120.0, -9.6, ms(y), v])
        col = MagicMock(name="annual_collection")
        col.select.return_value.getRegion.return_value.getInfo.return_value = rows
        return col

    @patch("luma_ge.temporal_segmentation.ee")
    @patch("luma_ge.temporal_segmentation.ensure_ee_initialized")
    def test_sample_pixel_trajectory_builds_dataframe(self, mock_init, mock_ee):
        comp = LandTrendr_fit()
        df = comp.sample_pixel_trajectory(
            lt_result=self._mock_lt_result(),
            point=(120.0, -9.6),
            years=self.YEARS,
            bands=["SWIR1"],
            annual_collection=self._mock_annual_collection(),
            driver_index="NBR",
        )
        mock_ee.Geometry.Point.assert_called_once_with([120.0, -9.6])
        assert list(df.index) == self.YEARS
        # Driver sign is un-inverted back to natural NBR orientation
        assert df.loc[2015, "NBR_observed"] == pytest.approx(0.60)
        assert df.loc[2017, "NBR_fitted"] == pytest.approx(0.20)
        assert list(df.index[df["is_vertex"]]) == [2015, 2017, 2020]
        assert df.loc[2017, "SWIR1_fitted"] == pytest.approx(0.30)
        assert df.loc[2016, "SWIR1_observed"] == pytest.approx(0.16)
        assert df["SWIR1_observed"].isna().sum() == 1  # masked 2018 observation
        assert df.attrs["driver_index"] == "NBR"

    @patch("luma_ge.temporal_segmentation.ee")
    @patch("luma_ge.temporal_segmentation.ensure_ee_initialized")
    def test_sample_pixel_trajectory_raises_on_masked_pixel(self, mock_init, mock_ee):
        lt = MagicMock()
        lt.select.return_value.reduceRegion.return_value.getInfo.return_value = {"LandTrendr": None}
        comp = LandTrendr_fit()
        with pytest.raises(ValueError, match="No LandTrendr fit"):
            comp.sample_pixel_trajectory(lt, (120.0, -9.6), self.YEARS)
        with pytest.raises(ValueError, match="Unsupported band"):
            comp.sample_pixel_trajectory(lt, (120.0, -9.6), self.YEARS, bands=["THERMAL"])

    @patch("luma_ge.temporal_segmentation.ee")
    @patch("luma_ge.temporal_segmentation.ensure_ee_initialized")
    def test_plot_pixel_trajectory_lt_gee_layout(self, mock_init, mock_ee):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        comp = LandTrendr_fit()
        df = comp.sample_pixel_trajectory(
            self._mock_lt_result(), (120.0, -9.6), self.YEARS,
            bands=["SWIR1"], annual_collection=self._mock_annual_collection(),
        )
        fig = comp.plot_pixel_trajectory(df, highlight_years={"historical": 2015, "baseline": 2020})
        # 1 vertex header strip + 2 series (NBR + SWIR1) x (observed + fitted) panels = 5 axes
        assert len(fig.axes) == 5
        assert "observed" in fig.axes[1].get_ylabel()
        assert "LandTrendr fit" in fig.axes[2].get_ylabel()
        plt.close(fig)

    def test_plot_trajectory_from_result_requires_segmentation_metadata(self):
        comp = LandTrendr_fit()
        with pytest.raises(ValueError, match="temporal_segmentation"):
            comp.plot_trajectory_from_result({"composites": {}}, (120.0, -9.6))

