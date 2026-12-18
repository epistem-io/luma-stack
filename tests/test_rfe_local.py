import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import ee
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from luma_ge.predictor import RFE_CV


def _make_synthetic_df(n_per_class: int = 40, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_per_class * 3
    y = np.repeat([1, 2, 3], n_per_class)

    # Informative bands strongly correlated with class
    b1 = y * 10.0 + rng.normal(0, 0.3, n)
    b2 = (y == 2).astype(float) * 15.0 + rng.normal(0, 0.3, n)
    b3 = -y * 5.0 + rng.normal(0, 0.3, n)

    # Pure noise bands
    noise1 = rng.normal(0, 1.0, n)
    noise2 = rng.normal(0, 1.0, n)
    noise3 = rng.normal(0, 1.0, n)

    return pd.DataFrame(
        {
            "ID_Kelas": y,
            "NDVI": b1,
            "MNDWI": b2,
            "ELEVATION": b3,
            "NOISE_1": noise1,
            "NOISE_2": noise2,
            "NOISE_3": noise3,
        }
    )


def test_rfe_local_dataframe_selects_informative_features_without_accuracy():
    df = _make_synthetic_df()
    features = ["NDVI", "MNDWI", "ELEVATION", "NOISE_1", "NOISE_2", "NOISE_3"]
    progress_events = []

    rfe = RFE_CV(
        training_data=df,
        class_property="ID_Kelas",
        features=features,
        n_features_to_select=2,
        cv=5,
        n_trees=30,
        seed=42,
        progress_callback=lambda done, total, stage: progress_events.append(
            (done, total, stage)
        ),
        verbose=False,
    )
    rfe.fit()

    selected = rfe.get_selected_features()
    assert len(selected) >= 2
    assert set(selected).issubset({"NDVI", "MNDWI", "ELEVATION"})
    assert not any(f.startswith("NOISE_") for f in selected)

    ranking = rfe.get_ranking()
    assert all(ranking[f] == 1 for f in selected)
    assert all(ranking[f] >= 1 for f in features)

    support = rfe.get_support()
    assert sum(support.values()) == len(selected)

    results_df = rfe.get_results_dataframe()
    assert list(results_df.columns) == [
        "Feature",
        "Rank",
        "Selected",
        "Status",
        "Importance",
    ]

    # Must NOT expose model accuracy attributes or methods
    assert not hasattr(rfe, "best_accuracy_")
    assert not hasattr(rfe, "accuracy_history_")
    assert not hasattr(rfe, "plot_accuracy_curve")
    assert not hasattr(rfe, "get_accuracy_dataframe")

    # Progress callback fired
    assert len(progress_events) > 0
    assert all(stage == "rfecv" for _, _, stage in progress_events)


def test_rfe_local_gee_extraction_single_call_drops_geometry():
    df = _make_synthetic_df(n_per_class=20)
    # Inject a NaN row to verify cleaning
    df.loc[0, "NDVI"] = np.nan

    mock_fc = MagicMock(spec=ee.FeatureCollection)
    mock_selected_fc = MagicMock(spec=ee.FeatureCollection)
    mock_balanced_fc = MagicMock(spec=ee.FeatureCollection)
    mock_fc.select.return_value = mock_selected_fc
    mock_selected_fc.aggregate_array.return_value.distinct.return_value.getInfo.return_value = [
        1,
        2,
        3,
    ]

    records = df.to_dict(orient="records")
    mock_balanced_fc.getInfo.return_value = {
        "features": [{"properties": r} for r in records]
    }

    features = ["NDVI", "MNDWI", "ELEVATION", "NOISE_1"]

    with patch("luma_ge.predictor.ensure_ee_initialized"):
        rfe = RFE_CV(
            training_data=mock_fc,
            class_property="ID_Kelas",
            features=features,
            n_features_to_select=2,
            cv=3,
            n_trees=20,
            max_samples=2000,
            verbose=False,
        )

    with patch("luma_ge.predictor.ee.List") as mock_ee_list, patch(
        "luma_ge.predictor.ee.FeatureCollection"
    ) as mock_ee_fc:
        mock_ee_fc.return_value.flatten.return_value = mock_balanced_fc
        rfe.fit()

    mock_fc.select.assert_called_once_with(
        propertySelectors=["NDVI", "MNDWI", "ELEVATION", "NOISE_1", "ID_Kelas"],
        retainGeometry=False,
    )
    mock_ee_list.assert_called_once_with([1, 2, 3])
    mock_selected_fc.size.assert_not_called()
    mock_selected_fc.toList.assert_not_called()
    assert len(rfe.get_selected_features()) >= 2


def test_rfe_local_dataframe_stratified_subsampling_when_exceeding_max_samples():
    df = _make_synthetic_df(n_per_class=30)  # 90 rows, 3 classes
    rfe = RFE_CV(
        training_data=df,
        class_property="ID_Kelas",
        features=["NDVI", "MNDWI", "ELEVATION", "NOISE_1"],
        n_features_to_select=2,
        cv=3,
        n_trees=20,
        max_samples=30,
        verbose=False,
    )
    sub_df = rfe._extract_dataframe()
    assert len(sub_df) == 30
    assert set(sub_df["ID_Kelas"].unique()) == {1, 2, 3}
    assert (sub_df["ID_Kelas"].value_counts() == 10).all()


def test_rfe_local_gee_extraction_paginates_via_compute_features():
    df = _make_synthetic_df(n_per_class=20)
    records = df.to_dict(orient="records")
    batch_1 = [{"properties": r} for r in records[:30]]
    batch_2 = [{"properties": r} for r in records[30:]]

    mock_fc = MagicMock(spec=ee.FeatureCollection)
    mock_selected_fc = MagicMock(spec=ee.FeatureCollection)
    mock_fc.select.return_value = mock_selected_fc

    features = ["NDVI", "MNDWI", "ELEVATION", "NOISE_1"]

    with patch("luma_ge.predictor.ensure_ee_initialized"), patch(
        "luma_ge.predictor.ee.data.computeFeatures",
        side_effect=[
            {"features": batch_1, "nextPageToken": "tok_2"},
            {"features": batch_2},
        ],
    ) as mock_compute:
        rfe = RFE_CV(
            training_data=mock_fc,
            class_property="ID_Kelas",
            features=features,
            n_features_to_select=2,
            cv=3,
            n_trees=20,
            max_samples=None,
            verbose=False,
        )
        rfe.fit()

    assert mock_compute.call_count == 2
    mock_selected_fc.size.assert_not_called()
    mock_selected_fc.toList.assert_not_called()
    assert len(rfe.get_selected_features()) >= 2


def test_rfe_local_select_bands_returns_recommended_image_stack():
    df = _make_synthetic_df(n_per_class=15)
    rfe = RFE_CV(
        training_data=df,
        class_property="ID_Kelas",
        features=["NDVI", "MNDWI", "ELEVATION", "NOISE_1"],
        n_features_to_select=2,
        cv=3,
        n_trees=20,
        verbose=False,
    ).fit()

    mock_image = MagicMock(spec=ee.Image)
    mock_out = MagicMock(spec=ee.Image)
    mock_image.select.return_value = mock_out

    res = rfe.select_bands(mock_image)
    assert res is mock_out
    mock_image.select.assert_called_once_with(rfe.get_selected_features())


def test_rfe_local_validation_and_cv_clamping():
    # Clamps cv when smallest class has fewer samples than cv
    df_small = _make_synthetic_df(n_per_class=3)
    rfe = RFE_CV(
        training_data=df_small,
        class_property="ID_Kelas",
        features=["NDVI", "MNDWI", "NOISE_1"],
        n_features_to_select=1,
        cv=5,
        n_trees=10,
        verbose=False,
    )
    rfe.fit()
    assert len(rfe.get_selected_features()) >= 1

    # Single class raises ValueError
    df_one_class = df_small[df_small["ID_Kelas"] == 1].copy()
    with pytest.raises(ValueError, match="2 distinct classes"):
        RFE_CV(
            training_data=df_one_class,
            class_property="ID_Kelas",
            features=["NDVI", "MNDWI"],
            n_features_to_select=1,
            cv=2,
            verbose=False,
        ).fit()

    # Invalid step / n_features_to_select
    with pytest.raises(ValueError):
        RFE_CV(
            training_data=df_small,
            class_property="ID_Kelas",
            features=["NDVI", "MNDWI"],
            n_features_to_select=5,
            verbose=False,
        )

    with pytest.raises(ValueError):
        RFE_CV(
            training_data=df_small,
            class_property="ID_Kelas",
            features=["NDVI", "MNDWI"],
            step=1.5,
            verbose=False,
        )


def test_rfe_cv_plot_feature_importance():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = _make_synthetic_df(n_per_class=20)
    rfe = RFE_CV(
        training_data=df,
        class_property="ID_Kelas",
        features=["NDVI", "MNDWI", "ELEVATION", "NOISE_1", "NOISE_2"],
        n_features_to_select=2,
        cv=3,
        n_trees=20,
        verbose=False,
    ).fit()

    assert not hasattr(rfe, "plot_feature_rankings")

    results_df = rfe.get_results_dataframe()
    selected_imps = results_df[results_df["Selected"]]["Importance"].tolist()
    assert selected_imps == sorted(selected_imps, reverse=True)

    fig_all = rfe.plot_feature_importance(show_eliminated=True)
    assert isinstance(fig_all, matplotlib.figure.Figure)
    plt.close(fig_all)

    fig_top = rfe.plot_feature_importance(top_n=2, show_eliminated=False)
    assert isinstance(fig_top, matplotlib.figure.Figure)
    assert len(fig_top.axes[0].patches) == 2
    plt.close(fig_top)

    with pytest.raises(ValueError):
        rfe.plot_feature_importance(top_n=0)
