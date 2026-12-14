"""Unit tests for Sensor Identification and Sensor-Aware Predictor Availability."""
from unittest.mock import MagicMock, patch
import pytest

from luma_ge import predictor as predictor_module
from luma_ge.predictor import (
    sensor_detector,
    predictor_catalog,
    SpectralCalculator,
    PredictorCalculation,
    distance_calculator,
)


class Testsensor_detector:
    def test_normalize_sensor_name_landsat(self):
        assert sensor_detector.normalize_sensor_name("Landsat") == "LANDSAT"
        assert sensor_detector.normalize_sensor_name("landsat 8") == "LANDSAT"
        assert sensor_detector.normalize_sensor_name("L8_SR") == "LANDSAT"
        assert sensor_detector.normalize_sensor_name("LC08") == "LANDSAT"
        assert sensor_detector.normalize_sensor_name("L5_SR") == "LANDSAT"
        assert sensor_detector.normalize_sensor_name("L1_RAW") == "LANDSAT"

    def test_normalize_sensor_name_sentinel(self):
        assert sensor_detector.normalize_sensor_name("Sentinel") == "SENTINEL"
        assert sensor_detector.normalize_sensor_name("Sentinel-2") == "SENTINEL"
        assert sensor_detector.normalize_sensor_name("S2_SR") == "SENTINEL"
        assert sensor_detector.normalize_sensor_name("COPERNICUS/S2_SR") == "SENTINEL"

    def test_normalize_sensor_name_unknown(self):
        assert sensor_detector.normalize_sensor_name("MODIS") == "UNKNOWN"
        assert sensor_detector.normalize_sensor_name(None) == "UNKNOWN"
        assert sensor_detector.normalize_sensor_name("") == "UNKNOWN"

    def test_detect_from_bands_sentinel(self):
        bands = ["BLUE", "GREEN", "RED", "NIR", "RED_EDGE1", "RED_EDGE2", "SWIR1", "SWIR2"]
        assert sensor_detector.detect_sensor_from_bands(bands) == "SENTINEL"

        bands_raw = ["B2", "B3", "B4", "B5", "B8", "B8A"]
        assert sensor_detector.detect_sensor_from_bands(bands_raw) == "SENTINEL"

    def test_detect_from_bands_landsat(self):
        bands = ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2", "THERMAL"]
        assert sensor_detector.detect_sensor_from_bands(bands) == "LANDSAT"

        bands_sr = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "QA_PIXEL"]
        assert sensor_detector.detect_sensor_from_bands(bands_sr) == "LANDSAT"

        bands_standard = ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"]
        assert sensor_detector.detect_sensor_from_bands(bands_standard) == "LANDSAT"

    def test_detect_sensor_combined(self):
        # Hint takes priority
        assert sensor_detector.detect_sensor(sensor_hint="Sentinel-2") == "SENTINEL"
        # Falls back to bands
        assert sensor_detector.detect_sensor(band_names=["RED_EDGE1", "NIR"]) == "SENTINEL"
        assert sensor_detector.detect_sensor(band_names=["THERMAL", "NIR"]) == "LANDSAT"


class Testpredictor_catalog:
    def test_landsat_availability(self):
        res = predictor_catalog.check_availability(
            sensor="Landsat",
            start_date="2018-01-01",
            end_date="2018-12-31"
        )
        # EBBI should be available on Landsat
        assert res["EBBI"]["available"] is True
        assert res["EBBI"]["disabled"] is False

        # MCARI & RENDVI should be disabled on Landsat
        assert res["MCARI"]["available"] is False
        assert res["MCARI"]["disabled"] is True
        assert "Sentinel-2" in res["MCARI"]["reason"]

        assert res["RENDVI"]["available"] is False
        assert res["RENDVI"]["disabled"] is True

        # ALOS PALSAR available for 2018
        assert res["HH"]["available"] is True
        assert res["HV"]["available"] is True
        assert res["HV-HH Ratio"]["available"] is True

        # Sentinel-1 radar available on Landsat (>= Oct 2014, resampled to 30m)
        assert res["VV"]["available"] is True
        assert res["VH"]["available"] is True
        assert res["VV-VH Ratio"]["available"] is True

        # Universal indices available
        assert res["NDVI"]["available"] is True
        assert res["MNDWI"]["available"] is True
        assert res["Elevation"]["available"] is True

    def test_sentinel_availability(self):
        res = predictor_catalog.check_availability(
            sensor="Sentinel",
            start_date="2020-01-01",
            end_date="2020-12-31"
        )
        # MCARI & RENDVI available on Sentinel
        assert res["MCARI"]["available"] is True
        assert res["RENDVI"]["available"] is True

        # EBBI disabled on Sentinel (no thermal)
        assert res["EBBI"]["available"] is False
        assert "Thermal" in res["EBBI"]["reason"]

        # Sentinel-1 radar available for 2020
        assert res["VV"]["available"] is True
        assert res["VH"]["available"] is True
        assert res["VV-VH Ratio"]["available"] is True

        # ALOS PALSAR disabled on Sentinel workflow
        assert res["HH"]["available"] is False

    def test_temporal_restrictions(self):
        # Sentinel-1 before Oct 2014
        res_old = predictor_catalog.check_availability(
            sensor="Sentinel",
            start_date="2012-01-01",
            end_date="2012-12-31"
        )
        assert res_old["VV"]["available"] is False
        assert "2014-10-03" in res_old["VV"]["reason"]

        # ALOS PALSAR gap year 2012
        res_gap = predictor_catalog.check_availability(
            sensor="Landsat",
            start_date="2012-01-01",
            end_date="2012-12-31"
        )
        assert res_gap["HH"]["available"] is False
        assert "Unavailable" in res_gap["HH"]["reason"]


class TestSpectralCalculatorSensorAwareness:
    @pytest.fixture
    def calc(self):
        with patch.object(predictor_module, "ensure_ee_initialized"):
            return SpectralCalculator()

    def test_get_available_indices_filter_sensor(self, calc):
        landsat_indices = calc.get_available_indices(sensor="LANDSAT")
        assert "EBBI" in landsat_indices
        assert "MCARI" not in landsat_indices
        assert "RENDVI" not in landsat_indices
        assert "NDVI" in landsat_indices

        sentinel_indices = calc.get_available_indices(sensor="SENTINEL")
        assert "MCARI" in sentinel_indices
        assert "RENDVI" in sentinel_indices
        assert "EBBI" not in sentinel_indices
        assert "NDVI" in sentinel_indices

    def test_validate_index_requirements(self, calc):
        s2_bands = ["BLUE", "GREEN", "RED", "NIR", "RED_EDGE1", "RED_EDGE2", "SWIR1", "SWIR2"]
        assert calc.validate_index_requirements("RENDVI", s2_bands) is True
        assert calc.validate_index_requirements("MCARI", s2_bands) is True
        assert calc.validate_index_requirements("EBBI", s2_bands) is False

        landsat_bands = ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2", "THERMAL"]
        assert calc.validate_index_requirements("EBBI", landsat_bands) is True
        assert calc.validate_index_requirements("RENDVI", landsat_bands) is False
        assert calc.validate_index_requirements("MCARI", landsat_bands) is False

    def test_build_spyndex_params_dynamic_bands(self, calc):
        image_mock = MagicMock()
        available = ["NIR", "RED", "GREEN", "BLUE", "SWIR1", "SWIR2", "RED_EDGE1", "RED_EDGE2", "THERMAL"]
        params = calc._build_spyndex_params(image_mock, available_bands=available)
        assert "N" in params
        assert "R" in params
        assert "RE1" in params
        assert "RE2" in params
        assert "T" in params


class TestPredictorCalculationOrchestrator:
    @pytest.fixture
    def pc(self):
        with patch.object(predictor_module, "ensure_ee_initialized"):
            return PredictorCalculation()

    def test_get_available_predictors_landsat(self, pc):
        summary = pc.get_available_predictors(sensor="Landsat", start_date="2020-01-01", end_date="2020-12-31")
        assert summary["sensor"] == "LANDSAT"
        assert summary["start_date"] == "2020-01-01"
        assert summary["end_date"] == "2020-12-31"
        assert summary["predictors"]["EBBI"]["available"] is True
        assert summary["predictors"]["RENDVI"]["available"] is False
        assert summary["available_count"] > 0

    def test_get_available_predictors_sentinel(self, pc):
        summary = pc.get_available_predictors(sensor="Sentinel-2", start_date="2020-01-01", end_date="2020-12-31")
        assert summary["sensor"] == "SENTINEL"
        assert summary["predictors"]["RENDVI"]["available"] is True
        assert summary["predictors"]["MCARI"]["available"] is True
        assert summary["predictors"]["EBBI"]["available"] is False

    def test_compute_predictors_auto_detects_sensor(self, pc):
        composite_mock = MagicMock()
        composite_mock.bandNames.return_value.getInfo.return_value = [
            "BLUE", "GREEN", "RED", "NIR", "RED_EDGE1", "RED_EDGE2", "SWIR1", "SWIR2"
        ]
        aoi_mock = MagicMock()
        config = {
            "individual_predictors": {
                "spectral_indices": ["NDVI", "RENDVI"]
            }
        }
        with patch.object(pc.spectral_calc, "calculate_indices") as mock_calc:
            mock_calc.return_value = MagicMock()
            mock_calc.return_value.bandNames.return_value.size.return_value.getInfo.return_value = 2

            res = pc.compute_predictors(
                composite=composite_mock,
                aoi=aoi_mock,
                predictor_config=config,
                collection=None
            )
            assert res["sensor"] == "SENTINEL"
            mock_calc.assert_called_once()
            # verify sensor was passed to calculate_indices
            _, kwargs = mock_calc.call_args
            assert kwargs.get("sensor") == "SENTINEL"

    def test_compute_predictors_legacy_terrain_uses_existing_calculators(self, pc):
        composite = MagicMock()
        composite.bandNames.return_value.getInfo.return_value = ["BLUE", "GREEN", "RED", "NIR"]
        aoi = MagicMock()
        elevation = MagicMock()
        slope = MagicMock()
        aspect = MagicMock()
        combined = MagicMock()
        elevation.addBands.return_value = combined
        combined.addBands.return_value = "terrain-image"

        with patch.object(pc.terrain_calc, "calculate_elevation", return_value=elevation) as calc_elevation, \
             patch.object(pc.terrain_calc, "calculate_slope", return_value=slope) as calc_slope, \
             patch.object(pc.terrain_calc, "calculate_aspect", return_value=aspect) as calc_aspect:
            result = pc.compute_predictors(
                composite=composite,
                aoi=aoi,
                predictor_config={"terrain": True},
                collection=None,
            )

        calc_elevation.assert_called_once_with(aoi)
        calc_slope.assert_called_once_with(aoi)
        calc_aspect.assert_called_once_with(aoi)
        assert result["predictors"]["terrain"] == "terrain-image"


class TestPipelineDataAcquisitionCrossReference:
    """Verifies that predictor.py seamlessly integrates with outputs from data_acquisition.py."""

    @pytest.fixture
    def pc(self):
        with patch.object(predictor_module, "ensure_ee_initialized"):
            return PredictorCalculation()

    def test_s2_pipeline_bands_integration(self, pc):
        # Bands produced by Reflectance_Data.get_s2_optical_data / rename_s2_bands
        s2_standard_bands = [
            'BLUE', 'GREEN', 'RED', 'RED_EDGE1', 'RED_EDGE2', 'RED_EDGE3',
            'NIR', 'RED_EDGE4', 'SWIR1', 'SWIR2'
        ]
        composite_mock = MagicMock()
        composite_mock.bandNames.return_value.getInfo.return_value = s2_standard_bands

        sensor = pc.detect_sensor(composite=composite_mock)
        assert sensor == "SENTINEL"

        # Verify that Sentinel-2 can compute RENDVI and MCARI with these exact bands
        assert pc.spectral_calc.validate_index_requirements("RENDVI", s2_standard_bands) is True
        assert pc.spectral_calc.validate_index_requirements("MCARI", s2_standard_bands) is True
        # And cannot compute EBBI (no thermal)
        assert pc.spectral_calc.validate_index_requirements("EBBI", s2_standard_bands) is False

    def test_landsat_pipeline_bands_with_thermal(self, pc):
        # Bands produced by Reflectance_Data.get_optical_data + get_thermal_bands
        landsat_bands = [
            'AEROSOL', 'BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2', 'THERMAL'
        ]
        composite_mock = MagicMock()
        composite_mock.bandNames.return_value.getInfo.return_value = landsat_bands

        sensor = pc.detect_sensor(composite=composite_mock)
        assert sensor == "LANDSAT"

        # Verify that Landsat can compute EBBI with these exact bands
        assert pc.spectral_calc.validate_index_requirements("EBBI", landsat_bands) is True
        # And cannot compute RENDVI (no red-edge)
        assert pc.spectral_calc.validate_index_requirements("RENDVI", landsat_bands) is False

    def test_landsat_mss_bands(self, pc):
        # Bands produced for Landsat 1-3 MSS in data_acquisition.py
        mss_bands = ['GREEN', 'RED', 'NIR1', 'NIR2']
        composite_mock = MagicMock()
        composite_mock.bandNames.return_value.getInfo.return_value = mss_bands

        sensor = pc.detect_sensor(composite=composite_mock)
        assert sensor == "LANDSAT"

    def test_resolve_date_range_from_quality_mosaic(self, pc):
        # final_Image.get_quality_mosaic sets 'date_range_start' and 'date_range_end'
        composite_mock = MagicMock()
        with patch.object(predictor_module.ee, "Dictionary") as mock_dict:
            # When get_props is called for composite_start_date: returns empty
            # When get_props is called for date_range_start: returns dates
            mock_dict.return_value.getInfo.side_effect = [
                {"s": None, "e": None},
                {"s": "2021-03-01", "e": "2021-09-30"}
            ]
            start, end = pc._resolve_date_range({}, composite=composite_mock)
            assert start == "2021-03-01"
            assert end == "2021-09-30"

    def test_landform_included_in_compute_predictors(self, pc):
        composite_mock = MagicMock()
        composite_mock.bandNames.return_value.getInfo.return_value = ['BLUE', 'GREEN', 'RED', 'NIR']
        aoi_mock = MagicMock()
        config = {
            "individual_predictors": {
                "landform": True,
                "elevation": True
            }
        }
        with patch.object(pc.terrain_calc, "calculate_elevation") as mock_elev, \
             patch.object(pc.terrain_calc, "get_landform") as mock_lf:
            mock_elev.return_value = MagicMock()
            mock_lf.return_value = MagicMock()

            res = pc.compute_predictors(
                composite=composite_mock,
                aoi=aoi_mock,
                predictor_config=config,
                collection=None
            )
            mock_lf.assert_called_once_with(aoi_mock)
            mock_elev.assert_called_once_with(aoi_mock)
            info_str = " ".join(res["predictor_info"])
            assert "Landform" in info_str
            assert "Elevation" in info_str


class TestDistanceCalculator:
    @pytest.fixture
    def dc(self):
        with patch.object(predictor_module, "ensure_ee_initialized"):
            return distance_calculator()

    def test_extract_s2_coastline_uses_aoi_buffer_only(self, dc):
        aoi_mock = MagicMock()
        buffered_geom = MagicMock()
        aoi_mock.buffer.return_value = buffered_geom

        with patch.object(predictor_module.ee, "FeatureCollection") as mock_fc, \
             patch.object(predictor_module.ee.Filter, "bounds") as mock_bounds:
            bounds_filter = MagicMock()
            mock_bounds.return_value = bounds_filter

            res = dc.extract_s2_coastline(aoi=aoi_mock, buffer_m=15000)

            aoi_mock.buffer.assert_called_once_with(15000)
            mock_fc.assert_called_once_with(dc.S2COAST_ASSET)
            mock_bounds.assert_called_once_with(buffered_geom)
            mock_fc.return_value.filter.assert_called_once_with(bounds_filter)
            assert res == mock_fc.return_value.filter.return_value

    def test_extract_grip4_roads_filters_main_roads(self, dc):
        aoi_mock = MagicMock()
        with patch.object(predictor_module.ee, "FeatureCollection") as mock_fc, \
             patch.object(predictor_module.ee.Filter, "bounds") as mock_bounds, \
             patch.object(predictor_module.ee.Filter, "inList") as mock_inlist:
            dc.extract_grip4_roads(aoi=aoi_mock, buffer_m=25000, main_roads_only=True)

            aoi_mock.buffer.assert_called_once_with(25000)
            assert mock_fc.call_count == len(dc.GRIP4_REGIONAL_ASSETS)
            mock_inlist.assert_called_with("GP_RTP", [1, 2, 3])

    def test_calculate_distance_to_roads_precomputed_mode(self, dc):
        aoi_mock = MagicMock()
        with patch.object(predictor_module.ee, "Image") as mock_img:
            resampled = mock_img.return_value.select.return_value.clamp.return_value.unmask.return_value.resample.return_value
            img_chain = resampled.clip.return_value.toFloat.return_value
            res = dc.calculate_distance_to_roads(
                aoi=aoi_mock,
                max_dist=30000,
                road_source="precomputed",
                precomputed_asset="projects/custom/assets/dist_roads_sea"
            )
            mock_img.assert_called_once_with("projects/custom/assets/dist_roads_sea")
            mock_img.return_value.select.return_value.clamp.return_value.unmask.return_value.resample.assert_called_once_with("bilinear")
            resampled.clip.assert_called_once_with(aoi_mock)
            img_chain.rename.assert_called_once_with("dist_roads")
            assert res == img_chain.rename.return_value

    def test_compute_fast_distance_uses_fast_distance_transform(self, dc):
        assert dc._resolve_compute_scale(max_dist=50000, neighborhood_px=1024) == 49.0
        assert dc._resolve_compute_scale(max_dist=20000, neighborhood_px=1024) == 30.0

        aoi_mock = MagicMock()
        mask_mock = MagicMock()
        gt_mask = mask_mock.unmask.return_value.gt.return_value
        clean_mask = gt_mask.reproject.return_value
        fdt_sqrt = clean_mask.fastDistanceTransform.return_value.sqrt.return_value
        dist_m = fdt_sqrt.multiply.return_value
        resampled = dist_m.clamp.return_value.unmask.return_value.resample.return_value
        final_img = resampled.clip.return_value.toFloat.return_value.rename.return_value

        with patch.object(predictor_module.ee.Image, "pixelArea") as mock_pa:
            res = dc._compute_fast_distance(
                source_binary_mask=mask_mock,
                aoi=aoi_mock,
                band_name="dist_coast",
                max_dist=50000,
                in_meters=True,
                neighborhood_px=1024
            )
            gt_mask.reproject.assert_called_once_with(crs="EPSG:4326", scale=49.0)
            clean_mask.fastDistanceTransform.assert_called_once_with(
                neighborhood=1024,
                units="pixels",
                metric="squared_euclidean"
            )
            dist_m.clamp.return_value.unmask.return_value.resample.assert_called_once_with("bilinear")
            resampled.clip.assert_called_once_with(aoi_mock)
            assert res == final_img

    def test_resolve_geometry_handles_feature_collection(self, dc):
        fc_mock = MagicMock(spec=predictor_module.ee.FeatureCollection)
        geom_mock = MagicMock()
        fc_mock.geometry.return_value = geom_mock
        assert dc._resolve_geometry(fc_mock) == geom_mock
        fc_mock.geometry.assert_called_once()


