import pytest
from unittest.mock import MagicMock, patch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from luma_ge.sample_data_quality import sample_quality, spectral_plotter


@pytest.fixture
def mock_ee_setup():
    """Create mocked training_data, image, and ensure_ee_initialized for offline unit testing."""
    with patch("luma_ge.sample_data_quality.ensure_ee_initialized") as mock_init:
        mock_image = MagicMock()
        mock_band_names = MagicMock()
        mock_band_names.getInfo.return_value = [
            "BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2",
            "NDVI", "EVI", "RENDVI", "MNDWI",
            "elevation", "slope", "landform",
            "S1_VV", "S1_VH", "NOISE_1", "NOISE_2"
        ]
        mock_image.bandNames.return_value = mock_band_names

        mock_fc = MagicMock()
        mock_distinct = MagicMock()
        mock_distinct.getInfo.return_value = {
            "features": [
                {"properties": {"class_id": 1, "class_name": "Primary Forest"}},
                {"properties": {"class_id": 2, "class_name": "Water Body"}},
                {"properties": {"class_id": 3, "class_name": "Built-up Area"}},
            ]
        }
        mock_fc.distinct.return_value = mock_distinct
        mock_region = MagicMock()

        yield mock_fc, mock_image, mock_region, mock_init


@pytest.fixture
def synthetic_predictor_df():
    """
    Generate a realistic multi-scale predictor stack DataFrame with:
    - Optical reflectance (0-1)
    - Collinear indices (NDVI, EVI, RENDVI)
    - Topographic continuous & discrete features (elevation 0-2000m, landform codes 11, 24, 41)
    - Radar dB (-25 to -5)
    - Pure random noise bands (NOISE_1, NOISE_2) to test RFECV vs Full Stack comparison
    """
    rng = np.random.RandomState(42)
    n_per_class = 80

    # Class 1: Primary Forest (high NDVI, high elevation, high SAR backscatter)
    c1 = pd.DataFrame({
        "class_id": 1,
        "BLUE": rng.normal(0.03, 0.005, n_per_class),
        "GREEN": rng.normal(0.06, 0.008, n_per_class),
        "RED": rng.normal(0.04, 0.006, n_per_class),
        "NIR": rng.normal(0.38, 0.03, n_per_class),
        "SWIR1": rng.normal(0.15, 0.02, n_per_class),
        "SWIR2": rng.normal(0.07, 0.01, n_per_class),
        "NDVI": rng.normal(0.81, 0.03, n_per_class),
        "EVI": rng.normal(0.65, 0.025, n_per_class),
        "RENDVI": rng.normal(0.58, 0.02, n_per_class),
        "MNDWI": rng.normal(-0.45, 0.04, n_per_class),
        "elevation": rng.normal(850.0, 60.0, n_per_class),
        "slope": rng.normal(18.0, 3.0, n_per_class),
        "landform": rng.choice([11, 12], size=n_per_class),
        "S1_VV": rng.normal(-7.5, 0.8, n_per_class),
        "S1_VH": rng.normal(-13.0, 0.9, n_per_class),
        "NOISE_1": rng.uniform(-100, 100, n_per_class),
        "NOISE_2": rng.uniform(-100, 100, n_per_class),
    })

    # Class 2: Water Body (low NIR, high MNDWI, low elevation, low SAR backscatter)
    c2 = pd.DataFrame({
        "class_id": 2,
        "BLUE": rng.normal(0.08, 0.01, n_per_class),
        "GREEN": rng.normal(0.09, 0.01, n_per_class),
        "RED": rng.normal(0.05, 0.008, n_per_class),
        "NIR": rng.normal(0.02, 0.005, n_per_class),
        "SWIR1": rng.normal(0.01, 0.003, n_per_class),
        "SWIR2": rng.normal(0.01, 0.003, n_per_class),
        "NDVI": rng.normal(-0.35, 0.05, n_per_class),
        "EVI": rng.normal(-0.15, 0.03, n_per_class),
        "RENDVI": rng.normal(-0.20, 0.03, n_per_class),
        "MNDWI": rng.normal(0.68, 0.04, n_per_class),
        "elevation": rng.normal(15.0, 4.0, n_per_class),
        "slope": rng.normal(0.5, 0.2, n_per_class),
        "landform": rng.choice([41, 42], size=n_per_class),
        "S1_VV": rng.normal(-21.0, 1.2, n_per_class),
        "S1_VH": rng.normal(-27.0, 1.2, n_per_class),
        "NOISE_1": rng.uniform(-100, 100, n_per_class),
        "NOISE_2": rng.uniform(-100, 100, n_per_class),
    })

    # Class 3: Built-up Area (moderate NIR, high SWIR, flat elevation, high VV)
    c3 = pd.DataFrame({
        "class_id": 3,
        "BLUE": rng.normal(0.14, 0.015, n_per_class),
        "GREEN": rng.normal(0.16, 0.015, n_per_class),
        "RED": rng.normal(0.19, 0.02, n_per_class),
        "NIR": rng.normal(0.22, 0.02, n_per_class),
        "SWIR1": rng.normal(0.32, 0.025, n_per_class),
        "SWIR2": rng.normal(0.28, 0.025, n_per_class),
        "NDVI": rng.normal(0.08, 0.03, n_per_class),
        "EVI": rng.normal(0.05, 0.02, n_per_class),
        "RENDVI": rng.normal(0.04, 0.02, n_per_class),
        "MNDWI": rng.normal(-0.30, 0.04, n_per_class),
        "elevation": rng.normal(45.0, 10.0, n_per_class),
        "slope": rng.normal(2.5, 0.8, n_per_class),
        "landform": rng.choice([24, 25], size=n_per_class),
        "S1_VV": rng.normal(-4.0, 1.0, n_per_class),
        "S1_VH": rng.normal(-11.0, 1.0, n_per_class),
        "NOISE_1": rng.uniform(-100, 100, n_per_class),
        "NOISE_2": rng.uniform(-100, 100, n_per_class),
    })

    return pd.concat([c1, c2, c3], ignore_index=True)


class TestSilhouetteSeparability:
    def test_compute_silhouette_analysis_well_separated(self, mock_ee_setup, synthetic_predictor_df):
        mock_fc, mock_image, mock_region, _ = mock_ee_setup
        sq = sample_quality(mock_fc, mock_image, "class_id", mock_region, class_name_property="class_name")

        rfecv_bands = ["NDVI", "MNDWI", "elevation", "S1_VV", "SWIR1"]
        res = sq.compute_silhouette_analysis(synthetic_predictor_df, bands=rfecv_bands)

        assert res["overall_score"] > 0.65
        assert res["samples_analyzed"] == len(synthetic_predictor_df)
        assert res["bands_used"] == rfecv_bands

        per_class_df = res["per_class_df"]
        assert len(per_class_df) == 3
        assert set(per_class_df["Class_Name"]) == {"Primary Forest", "Water Body", "Built-up Area"}
        assert (per_class_df["Negative_Ratio"] == 0.0).all()

    def test_negative_ratio_detects_mislabeled_samples(self, mock_ee_setup, synthetic_predictor_df):
        mock_fc, mock_image, mock_region, _ = mock_ee_setup
        sq = sample_quality(mock_fc, mock_image, "class_id", mock_region, class_name_property="class_name")

        noisy_df = synthetic_predictor_df.copy()
        # Intentionally mislabel 15 Forest samples (rows 0..14) as Water Body (class_id=2)
        noisy_df.loc[0:14, "class_id"] = 2

        per_cls = sq.get_class_silhouette_df(noisy_df, bands=["NDVI", "MNDWI", "elevation", "S1_VV"])
        water_row = per_cls[per_cls["Class_ID"] == 2].iloc[0]
        assert water_row["Negative_Ratio"] > 0.10

    def test_get_separability_df_silhouette_and_backward_compatible_td(self, mock_ee_setup, synthetic_predictor_df):
        mock_fc, mock_image, mock_region, _ = mock_ee_setup
        sq = sample_quality(mock_fc, mock_image, "class_id", mock_region, class_name_property="class_name")

        clean_bands = ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"]

        # Default method='TD' must remain 100% compatible with luma-be
        td_df = sq.get_separability_df(synthetic_predictor_df, bands=clean_bands)
        assert "TD_Distance" in td_df.columns
        assert len(td_df) == 3

        # JM method
        jm_df = sq.get_separability_df(synthetic_predictor_df, method="JM", bands=clean_bands)
        assert "JM_Distance" in jm_df.columns
        assert len(jm_df) == 3

        # SILHOUETTE method
        sil_df = sq.get_separability_df(synthetic_predictor_df, method="SILHOUETTE", bands=clean_bands)
        assert "Silhouette_Score" in sil_df.columns
        assert len(sil_df) == 3
        assert (sil_df["Silhouette_Score"] > 0.50).all()
        assert sil_df["Separability_Level"].str.contains("Good Separability").all()

    def test_compare_predictor_sets(self, mock_ee_setup, synthetic_predictor_df):
        mock_fc, mock_image, mock_region, _ = mock_ee_setup
        sq = sample_quality(mock_fc, mock_image, "class_id", mock_region, class_name_property="class_name")

        predictor_sets = {
            "RFECV Clean Stack": ["NDVI", "MNDWI", "elevation", "S1_VV"],
            "Noisy Stack": ["NDVI", "MNDWI", "NOISE_1", "NOISE_2"],
            "Pure Noise": ["NOISE_1", "NOISE_2"],
        }
        comp_df = sq.compare_predictor_sets(synthetic_predictor_df, predictor_sets)

        assert len(comp_df) == 3
        # Sorted descending by Overall_Silhouette: RFECV Clean Stack should rank #1
        assert comp_df.iloc[0]["Predictor_Set"] == "RFECV Clean Stack"
        assert comp_df.iloc[-1]["Predictor_Set"] == "Pure Noise"
        assert comp_df.iloc[0]["Overall_Silhouette"] > comp_df.iloc[1]["Overall_Silhouette"]


class TestDimensionalityReductionVisualization:
    def test_compute_and_plot_tsne_2d_and_3d(self, mock_ee_setup, synthetic_predictor_df):
        mock_fc, mock_image, mock_region, _ = mock_ee_setup
        sq = sample_quality(mock_fc, mock_image, "class_id", mock_region, class_name_property="class_name")
        plotter = spectral_plotter(sq)

        bands = ["NDVI", "MNDWI", "elevation", "slope", "landform", "S1_VV", "S1_VH"]

        # Test stratified subsampling and coordinate computation
        coords_2d = sq.compute_tsne_coordinates(synthetic_predictor_df, bands=bands, n_components=2, max_samples=60)
        assert len(coords_2d) <= 60
        assert {"TSNE_1", "TSNE_2", "Class_Display"}.issubset(coords_2d.columns)

        # Interactive Plotly 2D
        fig_2d = plotter.plot_tsne(synthetic_predictor_df, bands=bands, n_components=2, max_samples=60, interactive=True)
        assert isinstance(fig_2d, go.Figure)

        # Interactive Plotly 3D
        fig_3d = plotter.plot_tsne(synthetic_predictor_df, bands=bands, n_components=3, max_samples=60, interactive=True)
        assert isinstance(fig_3d, go.Figure)

        # Static Matplotlib 2D
        fig_mpl = plotter.plot_tsne(synthetic_predictor_df, bands=bands, n_components=2, max_samples=60, interactive=False)
        assert isinstance(fig_mpl, plt.Figure)
        plt.close(fig_mpl)

    def test_compute_and_plot_pca_with_loadings(self, mock_ee_setup, synthetic_predictor_df):
        mock_fc, mock_image, mock_region, _ = mock_ee_setup
        sq = sample_quality(mock_fc, mock_image, "class_id", mock_region, class_name_property="class_name")
        plotter = spectral_plotter(sq)

        bands = ["BLUE", "GREEN", "RED", "NIR", "NDVI", "MNDWI", "elevation", "S1_VV"]
        pca_res = sq.compute_pca_coordinates(synthetic_predictor_df, bands=bands, n_components=2)

        assert not pca_res["coordinates_df"].empty
        assert len(pca_res["explained_variance_ratio"]) == 2
        assert not pca_res["loadings_df"].empty
        assert "Magnitude" in pca_res["loadings_df"].columns

        # Interactive Plotly with loadings
        fig_pca = plotter.plot_pca(synthetic_predictor_df, bands=bands, n_components=2, show_loadings=True, interactive=True)
        assert isinstance(fig_pca, go.Figure)
        assert len(fig_pca.layout.annotations) > 0

        # Static Matplotlib with loadings
        fig_mpl = plotter.plot_pca(synthetic_predictor_df, bands=bands, n_components=2, show_loadings=True, interactive=False)
        assert isinstance(fig_mpl, plt.Figure)
        plt.close(fig_mpl)
