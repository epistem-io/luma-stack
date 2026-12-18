"""Unit tests for terrain_calculator edge-masking and DEM loading behaviour. Earth Engine calls are mocked."""
from unittest.mock import MagicMock, patch
import pytest

from luma_ge import predictor as predictor_module


@pytest.fixture
def tc():
    with patch.object(predictor_module, "ensure_ee_initialized"):
        yield predictor_module.terrain_calculator()


class TestTerrainDerivativeOrder:
    def test_calculate_elevation_clips_to_aoi(self, tc):
        aoi = MagicMock(name="aoi")
        with patch.object(predictor_module, "ee") as ee_mock:
            unclipped = ee_mock.Image.return_value.select.return_value.rename.return_value
            result = tc.calculate_elevation(aoi, dem_source="NASADEM")

            ee_mock.Image.assert_called_once_with("NASA/NASADEM_HGT/001")
            ee_mock.Image.return_value.select.assert_called_once_with("elevation")
            ee_mock.Image.return_value.select.return_value.rename.assert_called_once_with("elevation")
            unclipped.clip.assert_called_once_with(aoi)
            assert result is unclipped.clip.return_value

    def test_calculate_slope_computes_before_clipping_nasadem(self, tc):
        aoi = MagicMock(name="aoi")
        with patch.object(predictor_module, "ee") as ee_mock:
            unclipped_dem = ee_mock.Image.return_value.select.return_value.rename.return_value
            slope_raw = ee_mock.Terrain.slope.return_value

            result = tc.calculate_slope(aoi, dem_source="NASADEM")

            unclipped_dem.clip.assert_not_called()
            ee_mock.Terrain.slope.assert_called_once_with(unclipped_dem)
            slope_raw.clip.assert_called_once_with(aoi)
            slope_raw.clip.return_value.rename.assert_called_once_with("slope")
            assert result is slope_raw.clip.return_value.rename.return_value

    def test_calculate_aspect_computes_before_clipping_nasadem(self, tc):
        aoi = MagicMock(name="aoi")
        with patch.object(predictor_module, "ee") as ee_mock:
            unclipped_dem = ee_mock.Image.return_value.select.return_value.rename.return_value
            aspect_raw = ee_mock.Terrain.aspect.return_value

            result = tc.calculate_aspect(aoi, dem_source="NASADEM")

            unclipped_dem.clip.assert_not_called()
            ee_mock.Terrain.aspect.assert_called_once_with(unclipped_dem)
            aspect_raw.clip.assert_called_once_with(aoi)
            aspect_raw.clip.return_value.rename.assert_called_once_with("aspect")
            assert result is aspect_raw.clip.return_value.rename.return_value

    def test_copernicus_mosaic_preserves_projection_before_slope_and_aspect(self, tc):
        aoi = MagicMock(name="aoi")
        with patch.object(predictor_module, "ee") as ee_mock:
            dem_col = ee_mock.ImageCollection.return_value.select.return_value
            native_proj = dem_col.filterBounds.return_value.first.return_value.projection.return_value
            projected_mosaic = dem_col.mosaic.return_value.setDefaultProjection.return_value
            unclipped_dem = projected_mosaic.rename.return_value

            slope = tc.calculate_slope(aoi, dem_source="COPERNICUS")
            aspect = tc.calculate_aspect(aoi, dem_source="COPERNICUS")

            ee_mock.ImageCollection.assert_called_with("COPERNICUS/DEM/GLO30")
            dem_col.filterBounds.assert_called_with(aoi)
            dem_col.mosaic.return_value.setDefaultProjection.assert_called_with(native_proj)
            unclipped_dem.clip.assert_not_called()
            ee_mock.Terrain.slope.assert_called_once_with(unclipped_dem)
            ee_mock.Terrain.slope.return_value.clip.assert_called_once_with(aoi)
            ee_mock.Terrain.aspect.assert_called_once_with(unclipped_dem)
            ee_mock.Terrain.aspect.return_value.clip.assert_called_once_with(aoi)
            assert slope is ee_mock.Terrain.slope.return_value.clip.return_value.rename.return_value
            assert aspect is ee_mock.Terrain.aspect.return_value.clip.return_value.rename.return_value

    def test_fallback_to_nasadem_remains_unclipped_before_slope(self, tc):
        aoi = MagicMock(name="aoi")
        with patch.object(predictor_module, "ee") as ee_mock:
            ee_mock.ImageCollection.side_effect = RuntimeError("Copernicus unavailable")
            fallback_dem = ee_mock.Image.return_value.select.return_value.rename.return_value

            result = tc.calculate_slope(aoi, dem_source="COPERNICUS")

            ee_mock.Image.assert_called_once_with("NASA/NASADEM_HGT/001")
            fallback_dem.clip.assert_not_called()
            ee_mock.Terrain.slope.assert_called_once_with(fallback_dem)
            ee_mock.Terrain.slope.return_value.clip.assert_called_once_with(aoi)
            assert result is ee_mock.Terrain.slope.return_value.clip.return_value.rename.return_value
