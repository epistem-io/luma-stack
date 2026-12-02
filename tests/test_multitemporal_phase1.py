"""Unit tests for Phase 1: Imagery Correction (Topographic & BRDF) and Multitemporal Data Acquisition."""

from unittest.mock import MagicMock, patch
import pytest

from luma_ge.imagery_correction import Topographic_Correction, BRDF_Correction
from luma_ge.data_acquisition import Reflectance_Data, final_Image


def _make_chainable_ee_image(name="img"):
    """Create a chainable MagicMock behaving like an ee.Image for unit tests."""
    img = MagicMock(name=name)
    for method in (
        "select", "rename", "addBands", "multiply", "divide", "add", "subtract",
        "cos", "sin", "tan", "acos", "asin", "atan", "atan2", "pow", "sqrt",
        "abs", "mod", "max", "min", "clamp", "gt", "gte", "lt", "lte",
        "eq", "neq", "And", "Or", "mask", "unmask", "updateMask", "clip",
        "copyProperties", "set", "toFloat", "toInt", "round", "byte",
        "interpolate", "bitwiseAnd", "rightShift",
    ):
        getattr(img, method).return_value = img
    img.date.return_value = MagicMock(name="ee.Date")
    img.geometry.return_value.bounds.return_value.bounds.return_value.coordinates.return_value.get.return_value = MagicMock()
    img.geometry.return_value.buffer.return_value = MagicMock()
    img.propertyNames.return_value = MagicMock()
    img.bandNames.return_value.removeAll.return_value = MagicMock()
    img.bandNames.return_value.getInfo.return_value = ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"]
    return img


class TestBRDFCorrection:
    @patch("luma_ge.imagery_correction.ensure_ee_initialized")
    def test_band_constants_and_coefficients(self, mock_init):
        brdf = BRDF_Correction()
        mock_init.assert_called_once()
        assert brdf.DEFAULT_OPTICAL_BANDS == ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"]
        assert len(brdf.S2_OPTICAL_BANDS) == 10
        assert set(brdf.S2_OPTICAL_BANDS) == set(brdf.BAND_COEFFICIENTS.keys())
        assert brdf.BAND_COEFFICIENTS["NIR"]["f_iso"] == pytest.approx(0.3093)

    @patch("luma_ge.imagery_correction.ensure_ee_initialized")
    def test_invalid_band_list_raises(self, mock_init):
        brdf = BRDF_Correction()
        img = _make_chainable_ee_image()
        with pytest.raises(ValueError, match="No supported BRDF bands"):
            brdf.correct_image(img, band_list=["UNKNOWN_BAND"])

    @patch("luma_ge.imagery_correction.ee")
    @patch("luma_ge.imagery_correction.ensure_ee_initialized")
    def test_correct_image_uses_dynamic_date_rtlsr_and_avoids_fc_distance(self, mock_init, mock_ee):
        def _chain_num(val=0):
            m = MagicMock(name=f"num_{val}")
            for fn in ("add", "subtract", "multiply", "divide", "cos", "sin", "tan", "acos", "atan2", "sqrt", "max", "min"):
                getattr(m, fn).return_value = m
            return m

        mock_ee.Image.side_effect = lambda x=None: x if isinstance(x, MagicMock) else _make_chainable_ee_image()
        mock_ee.Image.pixelLonLat.return_value = _make_chainable_ee_image("lonlat")
        mock_ee.Image.constant.side_effect = lambda x=None: _make_chainable_ee_image("const")
        mock_ee.Number.side_effect = lambda x=None: _chain_num(x)

        brdf = BRDF_Correction()
        img = _make_chainable_ee_image("scene")
        result = brdf.correct_image(img, band_list=["BLUE", "NIR"], verbose=False)

        # Must query image.date() dynamically rather than a hardcoded date
        img.date.assert_called_once()
        img.addBands.assert_called()
        img.copyProperties.assert_called()
        # EECU optimization: must NOT call expensive FeatureCollection.distance()
        mock_ee.FeatureCollection.assert_not_called()
        # Must use latitude (index 1) from bounds centroid, not longitude (index 0)
        centroid_coords = img.geometry.return_value.bounds.return_value.centroid.return_value.coordinates.return_value
        centroid_coords.get.assert_called_with(1)
        assert result is not None

        # Also test view-only mode (normalize_sun_zenith=False)
        res_view_only = brdf.correct_image(img, band_list=["BLUE", "NIR"], normalize_sun_zenith=False, verbose=False)
        assert res_view_only is not None

    @patch("luma_ge.imagery_correction.ensure_ee_initialized")
    def test_correct_collection_maps_lazily(self, mock_init):
        brdf = BRDF_Correction()
        col = MagicMock()
        col.map.return_value = "mapped_collection"
        out = brdf.correct_collection(col, verbose=False)
        col.map.assert_called_once()
        assert out == "mapped_collection"


class TestTopographicCorrection:
    @patch("luma_ge.imagery_correction.ensure_ee_initialized")
    def test_init_and_defaults(self, mock_init):
        tc = Topographic_Correction()
        mock_init.assert_called_once()
        assert tc.DEFAULT_DEM_ASSET == "NASA/NASADEM_HGT/001"
        assert tc.DEFAULT_OPTICAL_BANDS == ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"]

    @patch("luma_ge.imagery_correction.ee")
    @patch("luma_ge.imagery_correction.ensure_ee_initialized")
    def test_correct_collection_maps_over_collection(self, mock_init, mock_ee):
        mock_ee.Image.return_value = _make_chainable_ee_image("dem")
        tc = Topographic_Correction()
        col = MagicMock()
        col.map.return_value = "topo_corrected_collection"
        out = tc.correct_collection(col, scale=30, verbose=False)
        col.map.assert_called_once()
        assert out == "topo_corrected_collection"


class TestRoy2016Harmonization:
    @patch("luma_ge.data_acquisition.ensure_ee_initialized")
    def test_hls_removed_from_reflectance_data(self, mock_init):
        rd = Reflectance_Data()
        assert not hasattr(rd, "HLS_DATASETS")
        assert not hasattr(rd, "get_hls_optical_data")

    @patch("luma_ge.data_acquisition.ee")
    @patch("luma_ge.data_acquisition.ensure_ee_initialized")
    def test_roy2016_rma_harmonization_applies_only_to_l4_l5_l7_and_preserves_alias(self, mock_init, mock_ee):
        mock_ee.Image.side_effect = lambda x=None: x if isinstance(x, MagicMock) else _make_chainable_ee_image()
        mock_ee.Image.constant.return_value = _make_chainable_ee_image("const")

        rd = Reflectance_Data()
        # Exact Roy et al. (2016, RSE 185, Table 2) RMA coefficients
        assert rd.LANDSAT_HARMONIZATION_COEFFICIENTS["slopes"]["BLUE"] == pytest.approx(0.9785)
        assert rd.LANDSAT_HARMONIZATION_COEFFICIENTS["intercepts"]["BLUE"] == pytest.approx(-0.0095)
        assert rd.LANDSAT_HARMONIZATION_COEFFICIENTS["slopes"]["NIR"] == pytest.approx(1.0073)
        assert rd.LANDSAT_HARMONIZATION_COEFFICIENTS["intercepts"]["NIR"] == pytest.approx(-0.0021)
        # Backwards-compatible alias points to same dict
        assert rd.BRDF_COEFFICIENTS is rd.LANDSAT_HARMONIZATION_COEFFICIENTS

        img_l5 = _make_chainable_ee_image("l5")
        out_l5 = rd.apply_landsat_harmonization(img_l5, "L5")
        img_l5.select.assert_called_with(["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"])
        assert out_l5 is not None

        # Deprecated alias delegates identically
        img_l7 = _make_chainable_ee_image("l7")
        out_l7 = rd.apply_brdf_harmonization(img_l7, "L7")
        img_l7.select.assert_called_with(["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"])
        assert out_l7 is not None

        img_l8 = _make_chainable_ee_image("l8")
        out_l8 = rd.apply_landsat_harmonization(img_l8, "L8")
        img_l8.select.assert_not_called()
        assert out_l8 is img_l8

    @patch("luma_ge.imagery_correction.Topographic_Correction")
    @patch("luma_ge.imagery_correction.BRDF_Correction")
    @patch("luma_ge.data_acquisition.ensure_ee_initialized")
    def test_multitemporal_physical_order_brdf_topo_then_landsat_harmonization(
        self, mock_init, mock_brdf_cls, mock_topo_cls
    ):
        call_order = []
        col_init = MagicMock(name="col_init")
        col_after_brdf = MagicMock(name="col_after_brdf")
        col_after_topo = MagicMock(name="col_after_topo")
        col_after_harm = MagicMock(name="col_after_harm")
        col_s2 = MagicMock(name="col_s2")

        def _brdf_fn(col, **kw):
            call_order.append(("brdf", col))
            return col_after_brdf if col is col_init else col

        def _topo_fn(col, **kw):
            call_order.append(("topo", col))
            return col_after_topo if col is col_after_brdf else col

        def _harm_map(fn):
            call_order.append(("landsat_harmonization", col_after_topo))
            return col_after_harm

        mock_brdf_cls.return_value.correct_collection.side_effect = _brdf_fn
        mock_topo_cls.return_value.correct_collection.side_effect = _topo_fn
        col_after_topo.map.side_effect = _harm_map
        col_after_harm.set.return_value = col_after_harm
        col_s2.set.return_value = col_s2

        rd = Reflectance_Data()
        rd.get_optical_data = MagicMock(return_value=(col_init, {"total_images": 3}))
        rd.get_s2_optical_data = MagicMock(return_value=(col_s2, {"total_images": 3}))

        rd.get_multitemporal_optical_data(
            aoi=MagicMock(),
            periods={
                "historical": {"start_date": 2005, "end_date": 2005, "sensor": "L5_SR"},
                "baseline": {"start_date": 2024, "end_date": 2024, "sensor": "S2_SR"},
            },
            harmonize_landsat=True,
            apply_brdf=True,
            apply_topo_correction=True,
            verbose=False,
            compute_detailed_stats=False,
        )
        # L5_SR runs BRDF -> SCSc Topo -> Roy RMA harmonization; S2_SR runs BRDF -> SCSc Topo
        assert call_order == [
            ("brdf", col_init),
            ("topo", col_after_brdf),
            ("landsat_harmonization", col_after_topo),
            ("brdf", col_s2),
            ("topo", col_s2),
        ]

    @patch("luma_ge.data_acquisition.ensure_ee_initialized")
    def test_single_period_landsat8_preserves_aerosol_contract(self, mock_init):
        rd = Reflectance_Data()
        img = _make_chainable_ee_image("l8_single")
        rd.rename_landsat_bands(img, "L8")
        img.select.assert_called_with(
            ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"],
            ["AEROSOL", "BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"],
        )


class TestMultitemporalAcquisitionAndComposites:
    @patch("luma_ge.data_acquisition.ensure_ee_initialized")
    def test_get_multitemporal_optical_data_sorts_chronologically_and_routes(self, mock_init):
        rd = Reflectance_Data()
        col_opt = MagicMock(name="col_opt")
        col_s2 = MagicMock(name="col_s2")
        rd.get_optical_data = MagicMock(return_value=(col_opt, {"total_images": 5}))
        rd.get_s2_optical_data = MagicMock(return_value=(col_s2, {"total_images": 8}))

        aoi = MagicMock()
        periods = {
            "baseline": {"start_date": 2024, "end_date": 2024, "sensor": "S2_SR", "cloud_cover": 20},
            "historical": {"start_date": 1995, "end_date": 1995, "sensor": "L5_SR", "cloud_cover": 30},
        }
        res = rd.get_multitemporal_optical_data(
            aoi=aoi,
            periods=periods,
            harmonize_landsat=True,
            verbose=False,
            compute_detailed_stats=False,
        )
        # Historical (1995) must be ordered before Baseline (2024)
        assert res["period_order"] == ["historical", "baseline"]
        assert set(res["periods"].keys()) == {"historical", "baseline"}
        rd.get_optical_data.assert_called_once()
        rd.get_s2_optical_data.assert_called_once()
        # L5 collection should have Roy 2016 mapped with unary callback (co_argcount == 1)
        col_opt.map.assert_called_once()
        mapped_fn = col_opt.map.call_args.args[0]
        assert mapped_fn.__code__.co_argcount == 1

    @patch("luma_ge.data_acquisition.ee.Date")
    @patch("luma_ge.data_acquisition.ee.Reducer")
    @patch("luma_ge.data_acquisition.ensure_ee_initialized")
    def test_get_temporal_composite_preserves_dict_contract_and_supports_return_image_only(
        self, mock_init, mock_reducer, mock_date
    ):
        mock_reducer.median.return_value = "median"
        mock_date.return_value.format.return_value = "2024-01-01"

        fi = final_Image()
        col = MagicMock()
        img = _make_chainable_ee_image("comp")
        col.reduce.return_value = img
        aoi = MagicMock()

        res_dict = fi.get_temporal_composite(col, aoi, verbose=False)
        assert isinstance(res_dict, dict)
        assert set(res_dict.keys()) == {"image", "metadata", "coverage"}

        res_img = fi.get_temporal_composite(col, aoi, verbose=False, return_image_only=True)
        assert res_img is img

    @patch("luma_ge.data_acquisition.ee.Image")
    @patch("luma_ge.data_acquisition.ensure_ee_initialized")
    def test_get_multitemporal_composites_drops_aerosol_and_intersects_bands(
        self, mock_init, mock_ee_image
    ):
        mock_ee_image.side_effect = lambda x=None: x if isinstance(x, MagicMock) else _make_chainable_ee_image()
        fi = final_Image()
        fi.get_temporal_composite = MagicMock(
            side_effect=lambda collection, aoi, **kwargs: {
                "image": _make_chainable_ee_image("comp"),
                "metadata": {},
                "coverage": None,
            }
        )
        fi.histogram_match = MagicMock(side_effect=lambda source_image, **kwargs: source_image)

        aoi = MagicMock()
        # Case 1: L8_SR (has AEROSOL) + S2_SR (has RED_EDGE1..4) -> common 6 bands without AEROSOL
        mt_input = {
            "periods": {
                "historical": {"collection": MagicMock(), "sensor": "L8_SR"},
                "baseline": {"collection": MagicMock(), "sensor": "S2_SR"},
            },
            "period_order": ["historical", "baseline"],
        }
        out = fi.get_multitemporal_composites(
            mt_input,
            aoi=aoi,
            reference_period="baseline",
            histogram_match=True,
            verbose=False,
        )
        assert out["common_bands"] == ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"]
        assert "AEROSOL" not in out["common_bands"]
        fi.histogram_match.assert_called_once()

        # Case 2: L1_RAW (MSS: GREEN, RED, NIR1, NIR2->NIR) + L5_SR -> common 3 bands ['GREEN', 'RED', 'NIR']
        mt_mss = {
            "periods": {
                "historical": {"collection": MagicMock(), "sensor": "L1_RAW"},
                "baseline": {"collection": MagicMock(), "sensor": "L5_SR"},
            },
            "period_order": ["historical", "baseline"],
        }
        out_mss = fi.get_multitemporal_composites(
            mt_mss,
            aoi=aoi,
            reference_period="baseline",
            histogram_match=True,
            verbose=False,
        )
        assert out_mss["common_bands"] == ["GREEN", "RED", "NIR"]

    @patch("luma_ge.data_acquisition.ee")
    @patch("luma_ge.data_acquisition.ensure_ee_initialized")
    def test_histogram_match_single_reduce_region_and_two_step_interpolate(
        self, mock_init, mock_ee
    ):
        mock_ee.FeatureCollection = type("FakeFC", (), {})
        mock_ee.Image.cat.return_value = _make_chainable_ee_image("cat_matched")
        mock_ee.Image.side_effect = lambda x=None: x if isinstance(x, MagicMock) else _make_chainable_ee_image()

        fi = final_Image()
        src = _make_chainable_ee_image("src")
        ref = _make_chainable_ee_image("ref")
        region = MagicMock()

        out = fi.histogram_match(
            source_image=src,
            reference_image=ref,
            region=region,
            bands=["BLUE", "RED"],
            scale=30,
            max_buckets=128,
        )
        # Single reduceRegion per image (not per band)
        assert src.reduceRegion.call_count == 1
        assert ref.reduceRegion.call_count == 1
        # Two interpolate() calls per band (src CDF + inverse ref CDF) -> 4 calls for 2 bands
        assert src.interpolate.call_count == 4
        assert out is not None

class TestPIFNormalization:
    @patch("luma_ge.imagery_correction.ensure_ee_initialized")
    def test_validate_params_rejects_invalid_metric_and_percentile(self, mock_init):
        from luma_ge.imagery_correction import PIF_Normalization

        pif = PIF_Normalization()
        with pytest.raises(ValueError, match="Unsupported PIF spectralDistance metric"):
            pif._validate_params("invalid_metric", 10.0, (0.5, 2.0))
        with pytest.raises(ValueError, match="pif_percentile"):
            pif._validate_params("sid", 0.0, (0.5, 2.0))
        with pytest.raises(ValueError, match="scale_bounds"):
            pif._validate_params("sid", 10.0, (2.0, 1.0))

    @patch("luma_ge.imagery_correction.ee")
    @patch("luma_ge.imagery_correction.ensure_ee_initialized")
    def test_normalize_image_sid_clamps_positive_and_runs_linear_fit(self, mock_init, mock_ee):
        from luma_ge.imagery_correction import PIF_Normalization

        def _chain(name):
            m = MagicMock(name=name)
            for fn in (
                "select", "toFloat", "mask", "reduce", "And", "updateMask",
                "max", "spectralDistance", "rename", "lte", "selfMask",
                "multiply", "add", "addBands", "copyProperties",
                "gte", "Not",
            ):
                getattr(m, fn).return_value = m
            m.propertyNames.return_value = ["system:index"]
            return m

        src = _chain("src")
        ref = _chain("ref")
        mock_ee.Image.side_effect = lambda x: x
        mock_ee.Image.cat.return_value = _chain("cat")
        mock_ee.Number.side_effect = lambda x: _chain("num")
        mock_ee.List.return_value.reduce.return_value = _chain("first_non_null")
        mock_ee.FeatureCollection = type("FakeFC", (), {})

        pif = PIF_Normalization()
        res = pif.normalize_image(
            source_image=src,
            reference_image=ref,
            region=MagicMock(name="geom"),
            bands=["BLUE", "RED", "NIR"],
            metric="sid",
            pif_percentile=10.0,
            return_diagnostics=True,
            verbose=False,
        )
        assert set(res.keys()) == {"image", "pif_mask", "distance_image", "coefficients"}
        src.max.assert_called_with(1e-4)
        src.spectralDistance.assert_called_once()
        assert mock_ee.Reducer.linearFit.call_count == 3

    @patch("luma_ge.imagery_correction.PIF_Normalization")
    @patch("luma_ge.data_acquisition.ensure_ee_initialized")
    def test_get_multitemporal_composites_routes_pif_without_breaking_cdf(self, mock_init, mock_pif_cls):
        from luma_ge.data_acquisition import final_Image

        fi = final_Image()
        img_hist = MagicMock(name="hist_img")
        img_base = MagicMock(name="base_img")
        for im in (img_hist, img_base):
            im.toFloat.return_value = im
            im.select.return_value = im

        fi.get_temporal_composite = MagicMock(side_effect=[
            {"image": img_hist, "metadata": {}, "coverage": None},
            {"image": img_base, "metadata": {}, "coverage": None},
        ])
        fi.histogram_match = MagicMock()
        mock_pif = MagicMock()
        mock_pif.normalize_image.return_value = "pif_normalized_hist"
        mock_pif_cls.return_value = mock_pif

        res = fi.get_multitemporal_composites(
            collections_by_period={
                "periods": {
                    "historical": {"collection": MagicMock(), "sensor": "L5_SR"},
                    "baseline": {"collection": MagicMock(), "sensor": "L8_SR"},
                },
                "period_order": ["historical", "baseline"],
            },
            aoi=MagicMock(),
            reference_period="baseline",
            radiometric_matching="pif",
            pif_metric="sid",
            pif_percentile=15.0,
            verbose=False,
        )
        fi.histogram_match.assert_not_called()
        mock_pif.normalize_image.assert_called_once()
        assert res["composites"]["historical"] == "pif_normalized_hist"
        assert res["radiometric_matching"] == "pif"
        assert res["histogram_matched"] is False
