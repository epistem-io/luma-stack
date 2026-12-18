"""Unit tests for Phase 1 Spatial Uncertainty / Confusion Raster in luma_ge.classification."""

from collections import OrderedDict
from unittest.mock import MagicMock, patch
import math
import numpy as np
import pandas as pd
import pytest

import luma_ge
from luma_ge.classification import Generate_LULC


# ---------------------------------------------------------------------------
# Minimal NumPy-backed fake Earth Engine Image to execute real GEE expressions
# ---------------------------------------------------------------------------

class _FakeReducer:
    def __init__(self, kind: str):
        self.kind = kind
        self.weighted = True

    def unweighted(self):
        self.weighted = False
        return self


class _FakeEEArrayImage:
    """Represents a 1D-array pixel image produced by ``image.toArray()``."""

    def __init__(self, data: np.ndarray, mask: np.ndarray):
        # data shape: (H, W, K)
        self.data = np.asarray(data, dtype=np.float64)
        self.mask = np.asarray(mask, dtype=bool)

    def arrayArgmax(self):
        # Returns 1-element array per pixel holding the winning index
        idx = np.argmax(self.data, axis=-1)[..., None].astype(np.float64)
        return _FakeEEArrayImage(idx, self.mask.copy())

    def arrayReduce(self, reducer: _FakeReducer, axes):
        if reducer.kind == "max":
            val = np.max(self.data, axis=-1, keepdims=True)
        elif reducer.kind == "sum":
            val = np.sum(self.data, axis=-1, keepdims=True)
        else:
            raise NotImplementedError(f"Unsupported arrayReduce reducer: {reducer.kind}")
        return _FakeEEArrayImage(val, self.mask.copy())

    def arrayGet(self, position):
        idx = position[0] if isinstance(position, (list, tuple)) else int(position)
        return _FakeEEImage(OrderedDict([("array", self.data[..., idx])]), mask=self.mask.copy())


class _FakeEEImage:
    """Lightweight multi-band NumPy image implementing GEE chaining semantics."""

    def __init__(self, bands, mask=None):
        if isinstance(bands, OrderedDict):
            self.bands = OrderedDict((k, np.asarray(v, dtype=np.float64)) for k, v in bands.items())
        elif isinstance(bands, dict):
            self.bands = OrderedDict((k, np.asarray(v, dtype=np.float64)) for k, v in bands.items())
        else:
            raise TypeError("bands must be dict or OrderedDict")
        first = next(iter(self.bands.values()))
        self.shape = first.shape
        self._mask = np.ones(self.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)

    @property
    def band_names(self):
        return list(self.bands.keys())

    def _broadcast_other(self, other):
        if isinstance(other, _FakeEEImage):
            other_vals = list(other.bands.values())
            other_mask = other._mask
            if len(other_vals) == 1 and len(self.bands) > 1:
                other_vals = other_vals * len(self.bands)
            elif len(other_vals) != len(self.bands):
                raise ValueError(f"Band count mismatch: {len(self.bands)} vs {len(other_vals)}")
            return other_vals, self._mask & other_mask
        scalar = float(other)
        return [np.full(self.shape, scalar, dtype=np.float64) for _ in self.bands], self._mask.copy()

    def _binary_op(self, other, fn):
        if isinstance(other, _FakeEEImage) and len(self.bands) == 1 and len(other.bands) > 1:
            self_val = next(iter(self.bands.values()))
            out = OrderedDict((k, fn(self_val, v)) for k, v in other.bands.items())
            return _FakeEEImage(out, mask=self._mask & other._mask)
        other_vals, new_mask = self._broadcast_other(other)
        out = OrderedDict(
            (name, fn(arr, o_arr))
            for (name, arr), o_arr in zip(self.bands.items(), other_vals)
        )
        return _FakeEEImage(out, mask=new_mask)

    def _unary_op(self, fn):
        out = OrderedDict((k, fn(v)) for k, v in self.bands.items())
        return _FakeEEImage(out, mask=self._mask.copy())

    def toDouble(self):
        return self.toFloat()

    def toFloat(self):
        return self._unary_op(lambda a: a.astype(np.float64))

    def toInt(self):
        return self._unary_op(lambda a: np.trunc(a).astype(np.int32).astype(np.float64))

    def byte(self):
        return self._unary_op(lambda a: np.clip(np.trunc(a), 0, 255).astype(np.uint8).astype(np.float64))

    def round(self):
        return self._unary_op(lambda a: np.rint(a))

    def clamp(self, low, high):
        return self._unary_op(lambda a: np.clip(a, float(low), float(high)))

    def log(self):
        return self._unary_op(lambda a: np.log(a))

    def max(self, other):
        return self._binary_op(other, np.maximum)

    def multiply(self, other):
        return self._binary_op(other, lambda a, b: a * b)

    def divide(self, other):
        # Earth Engine returns zero on division by zero, including masked pixels.
        return self._binary_op(
            other, lambda a, b: np.divide(a, b, out=np.zeros_like(a), where=b != 0)
        )

    def subtract(self, other):
        return self._binary_op(other, lambda a, b: a - b)

    def eq(self, other):
        return self._binary_op(other, lambda a, b: (a == b).astype(np.float64))

    def gt(self, other):
        return self._binary_op(other, lambda a, b: (a > b).astype(np.float64))

    def lte(self, other):
        return self._binary_op(other, lambda a, b: (a <= b).astype(np.float64))

    def where(self, condition, value):
        cond_vals, cond_mask = self._broadcast_other(condition)
        rep_vals, rep_mask = self._broadcast_other(value)
        out = OrderedDict()
        for (name, arr), c_arr, r_arr in zip(self.bands.items(), cond_vals, rep_vals):
            out[name] = np.where(c_arr != 0, r_arr, arr)
        return _FakeEEImage(out, mask=cond_mask & rep_mask)

    def select(self, selector):
        names = list(self.bands.keys())
        if isinstance(selector, int):
            key = names[selector]
            return _FakeEEImage(OrderedDict([(key, self.bands[key].copy())]), mask=self._mask.copy())
        if isinstance(selector, str):
            return _FakeEEImage(OrderedDict([(selector, self.bands[selector].copy())]), mask=self._mask.copy())
        out = OrderedDict((s, self.bands[s].copy()) for s in selector)
        return _FakeEEImage(out, mask=self._mask.copy())

    def rename(self, new_names):
        if isinstance(new_names, str):
            new_names = [new_names]
        out = OrderedDict((n, arr.copy()) for n, arr in zip(new_names, self.bands.values()))
        return _FakeEEImage(out, mask=self._mask.copy())

    def reduce(self, reducer: _FakeReducer):
        stack = np.stack(list(self.bands.values()), axis=-1)
        if reducer.kind == "sum":
            reduced = np.sum(stack, axis=-1)
            if reducer.weighted:
                reduced *= self._mask
            return _FakeEEImage(OrderedDict([("sum", reduced)]), mask=self._mask.copy())
        if reducer.kind == "max":
            reduced = np.max(stack, axis=-1)
            return _FakeEEImage(OrderedDict([("max", reduced)]), mask=self._mask.copy())
        raise NotImplementedError(f"Unsupported reduce reducer: {reducer.kind}")

    def toArray(self):
        stack = np.stack(list(self.bands.values()), axis=-1)
        return _FakeEEArrayImage(stack, self._mask.copy())

    def remap(self, from_list, to_list):
        arr = next(iter(self.bands.values()))
        out = np.zeros_like(arr)
        for src, dst in zip(from_list, to_list):
            out = np.where(arr == src, float(dst), out)
        return _FakeEEImage(OrderedDict([("remapped", out)]), mask=self._mask.copy())

    def mask(self):
        return _FakeEEImage(OrderedDict([("mask", self._mask.astype(np.float64))]), mask=np.ones(self.shape, dtype=bool))

    def updateMask(self, mask_img):
        m_arr = next(iter(mask_img.bands.values()))
        return _FakeEEImage(
            OrderedDict((k, v.copy()) for k, v in self.bands.items()),
            mask=self._mask & (m_arr != 0),
        )

    def addBands(self, other):
        items = other if isinstance(other, (list, tuple)) else [other]
        out = OrderedDict((k, v.copy()) for k, v in self.bands.items())
        new_mask = self._mask.copy()
        for img in items:
            for k, v in img.bands.items():
                out[k] = v.copy()
            new_mask = new_mask & img._mask
        return _FakeEEImage(out, mask=new_mask)

    def arrayFlatten(self, axes):
        # For fake classify() output already storing K bands, rename to flattened names
        names = axes[0]
        return self.rename(names)

    def getInfo(self):  # pragma: no cover - must never be called inside graph builders
        raise AssertionError("Graph-building method unexpectedly called .getInfo()!")


def _patch_fake_ee(mock_ee, shape=(1, 4)):
    """Wire ``mock_ee`` to execute real NumPy math via ``_FakeEEImage``."""
    mock_ee.Image = _FakeEEImage
    mock_ee.Image.constant = staticmethod(
        lambda val: _FakeEEImage(OrderedDict([("constant", np.full(shape, float(val), dtype=np.float64))]))
    )

    def _cat(images):
        out = OrderedDict()
        mask = None
        for idx, img in enumerate(images):
            for k, v in img.bands.items():
                key = k if k not in out else f"{k}_{idx}"
                out[key] = v.copy()
            mask = img._mask.copy() if mask is None else (mask & img._mask)
        return _FakeEEImage(out, mask=mask)

    mock_ee.Image.cat = staticmethod(_cat)
    mock_ee.Reducer.sum.side_effect = lambda: _FakeReducer("sum")
    mock_ee.Reducer.max.side_effect = lambda: _FakeReducer("max")


# ---------------------------------------------------------------------------
# 1. Server-side GEE graph execution tests for compute_uncertainty_layers
# ---------------------------------------------------------------------------

class TestComputeUncertaintyLayersEEGraph:
    def test_removed_local_helpers_not_exposed_on_package_root(self):
        assert not hasattr(luma_ge, "compute_uncertainty_from_arrays")
        assert not hasattr(luma_ge, "compute_log_loss_from_arrays")
        assert luma_ge.is_ee_initialized() is False

    @patch("luma_ge.classification.ee")
    def test_gee_graph_matches_expected_values_including_ties_and_entropy(self, mock_ee):
        _patch_fake_ee(mock_ee, shape=(1, 5))

        # 5 pixels across non-contiguous classes [1, 4, 9]:
        # px0: [70, 20, 10] -> primary=1, runner_up=4, margin=0.50 -> conf=50
        # px1: [100, 0, 0]  -> primary=1, runner_up=4, margin=1.00 -> conf=0,   entropy=0
        # px2: [50, 50, 0]  -> exact tie: primary=1, runner_up=4 (!= 1) -> conf=100
        # px3: [33, 33, 33] -> uniform -> conf=100, entropy=100
        # px4: [10, 35, 55] -> primary=9, runner_up=4, margin=0.20 -> conf=80
        prob_stack = _FakeEEImage(OrderedDict([
            ("prob_Forest", [[70, 100, 50, 33, 10]]),
            ("prob_Crop", [[20, 0, 50, 33, 35]]),
            ("prob_Urban", [[10, 0, 0, 33, 55]]),
        ]))

        lulc = Generate_LULC()
        unc_img = lulc.compute_uncertainty_layers(
            prob_stack=prob_stack,
            class_ids=[1, 4, 9],
            probability_scale=100,
            include_entropy=True,
        )

        assert unc_img.band_names == ["confusion", "runner_up", "entropy"]
        assert unc_img.bands["confusion"].tolist() == [[50.0, 0.0, 100.0, 100.0, 80.0]]
        assert unc_img.bands["runner_up"].tolist() == [[4.0, 4.0, 4.0, 4.0, 4.0]]

        def _expected_entropy(vec):
            s = sum(vec)
            ps = [v / s for v in vec if v > 0]
            return round((-sum(p * math.log(p) for p in ps) / math.log(len(vec))) * 100)

        expected_ent = [
            _expected_entropy([70, 20, 10]),
            0,
            _expected_entropy([50, 50, 0]),
            100,
            _expected_entropy([10, 35, 55]),
        ]
        assert unc_img.bands["entropy"].tolist() == [expected_ent]

        # Scale invariance: 0..1 float stack yields identical confusion/runner_up/entropy
        unit_stack = _FakeEEImage(OrderedDict([
            ("prob_Forest", [[0.70, 1.00, 0.50, 1 / 3, 0.10]]),
            ("prob_Crop", [[0.20, 0.00, 0.50, 1 / 3, 0.35]]),
            ("prob_Urban", [[0.10, 0.00, 0.00, 1 / 3, 0.55]]),
        ]))
        unc_unit = lulc.compute_uncertainty_layers(
            prob_stack=unit_stack,
            class_ids=[1, 4, 9],
            probability_scale=100,
            include_entropy=True,
        )
        for band in ("confusion", "runner_up", "entropy"):
            np.testing.assert_array_equal(unc_unit.bands[band], unc_img.bands[band])

    @patch("luma_ge.classification.ee")
    def test_gee_graph_binary_and_zero_probability_edge_cases(self, mock_ee):
        _patch_fake_ee(mock_ee, shape=(1, 3))
        prob_stack = _FakeEEImage(OrderedDict([
            ("prob_A", [[80, 50, 0]]),
            ("prob_B", [[20, 50, 0]]),
        ]))
        unc_img = Generate_LULC().compute_uncertainty_layers(
            prob_stack=prob_stack,
            class_ids=[10, 20],
            include_entropy=True,
        )
        assert unc_img._mask.tolist() == [[True, True, False]]
        assert unc_img.bands["confusion"][unc_img._mask].tolist() == [40.0, 100.0]
        assert unc_img.bands["runner_up"][unc_img._mask].tolist() == [20.0, 20.0]
        assert unc_img.bands["entropy"][unc_img._mask].tolist() == [72.0, 100.0]

    @patch("luma_ge.classification.ee")
    def test_gee_graph_single_class_edge_case_preserves_mask(self, mock_ee):
        _patch_fake_ee(mock_ee, shape=(1, 2))
        mask = np.array([[True, False]])
        prob_stack = _FakeEEImage(OrderedDict([("prob_Only", [[100, 100]])]), mask=mask)

        lulc = Generate_LULC()
        unc_img = lulc.compute_uncertainty_layers(
            prob_stack=prob_stack,
            class_ids=[42],
            include_entropy=True,
        )
        assert unc_img.band_names == ["confusion", "runner_up", "entropy"]
        assert unc_img.bands["confusion"].tolist() == [[0.0, 0.0]]
        assert unc_img.bands["runner_up"].tolist() == [[42.0, 42.0]]
        assert unc_img.bands["entropy"].tolist() == [[0.0, 0.0]]
        assert unc_img._mask.tolist() == [[True, False]]

    @patch("luma_ge.classification.ee")
    def test_gee_graph_input_validation(self, mock_ee):
        _patch_fake_ee(mock_ee)
        lulc = Generate_LULC()
        with pytest.raises(ValueError, match="ee.Image"):
            lulc.compute_uncertainty_layers("not_an_image", class_ids=[1, 2])
        img = _FakeEEImage(OrderedDict([("prob_1", [[100]])]))
        with pytest.raises(ValueError, match="non-empty"):
            lulc.compute_uncertainty_layers(img, class_ids=[])
        with pytest.raises(ValueError, match="probability_scale"):
            lulc.compute_uncertainty_layers(img, class_ids=[1], probability_scale=-5)


# ---------------------------------------------------------------------------
# 3. soft_classification / classify_with_model / classify_multitemporal contracts
# ---------------------------------------------------------------------------

class TestSoftClassificationUncertaintyContracts:
    def _build_mock_training_setup(self, mock_ee, shape=(1, 3)):
        _patch_fake_ee(mock_ee, shape=shape)

        class _FakeFC:
            pass

        mock_ee.FeatureCollection = _FakeFC

        train_fc = _FakeFC()
        train_fc.aggregate_array = MagicMock(
            return_value=MagicMock(
                distinct=MagicMock(
                    return_value=MagicMock(
                        sort=MagicMock(
                            return_value=MagicMock(getInfo=MagicMock(return_value=[1, 2, 3]))
                        )
                    )
                )
            )
        )

        raw_probs = _FakeEEImage(OrderedDict([
            ("b0", [[0.7, 0.5, 0.2]]),
            ("b1", [[0.2, 0.5, 0.3]]),
            ("b2", [[0.1, 0.0, 0.5]]),
        ]))

        predictor_img = _FakeEEImage(OrderedDict([("BLUE", [[0.1, 0.2, 0.3]])]))
        predictor_img.bandNames = MagicMock(
            return_value=MagicMock(
                size=MagicMock(
                    return_value=MagicMock(
                        sqrt=MagicMock(return_value=MagicMock(ceil=MagicMock(return_value=2)))
                    )
                )
            )
        )
        predictor_img.classify = MagicMock(return_value=raw_probs)

        mock_rf = MagicMock()
        mock_trained = MagicMock()
        mock_rf.setOutputMode.return_value = mock_rf
        mock_rf.train.return_value = mock_trained
        mock_ee.Classifier.smileRandomForest.return_value = mock_rf

        return train_fc, predictor_img, mock_trained

    @patch("luma_ge.classification.ee")
    def test_optional_rank_preserves_sub_integer_differences(self, mock_ee):
        train, image, _ = self._build_mock_training_setup(mock_ee)
        image.classify.return_value = _FakeEEImage({
            "a": [[.501, .502, .50]], "b": [[.499, .498, .50]], "c": [[0, 0, 0]],
        })
        result, info = Generate_LULC().soft_classification(
            train, "class", image, mode="multiprobability", return_model=True,
            include_uncertainty=True, include_ranking=True,
        )
        assert "confusion_rank" in info["uncertainty_bands"]
        assert result.bands["confusion"].tolist() == [[100, 100, 100]]
        np.testing.assert_allclose(result.bands["confusion_rank"], [[99.8, 99.6, 100]])

    @patch("luma_ge.classification.ee")
    def test_rounding_and_large_scale(self, mock_ee):
        _, image, model = self._build_mock_training_setup(mock_ee)
        image.classify.return_value = _FakeEEImage({
            "a": [[.496, .1, 0]], "b": [[.504, .2, 0]], "c": [[0, .7, 0]],
        })
        for scale in (100, 1000):
            result = Generate_LULC().classify_with_model(
                model, image, mode="soft", class_ids=[10, 30, 70],
                probability_scale=scale, include_uncertainty=True, include_entropy=True,
            )
            assert result._mask.tolist() == [[True, True, False]]
            assert result.bands["classification"][0, 0] == 30
            assert result.bands["runner_up"][0, 0] == 10
            assert result.bands["prob_70"][0, 1] == .7 * scale
            assert result.bands["confidence"][0, 1] == .7 * scale
            assert result.bands["confusion"][0, 1] == .5 * scale
            assert result.bands["entropy"][0, 1] == round(.7298467 * scale)

    @patch("luma_ge.classification.ee")
    def test_smoothing_only_changes_map(self, mock_ee):
        _, image, model = self._build_mock_training_setup(mock_ee)
        kwargs = dict(mode="soft", class_ids=[1, 2, 3], include_uncertainty=True, include_entropy=True)
        ge = Generate_LULC()
        original = ge.classify_with_model(model, image, **kwargs)
        neighbour = _FakeEEImage({"a": [[.1]*3], "b": [[.8]*3], "c": [[.1]*3]})
        with patch.object(_FakeEEImage, "convolve", create=True, return_value=neighbour):
            mapped = ge.classify_with_model(model, image, spatial_smoothing=True, **kwargs)
        assert mapped.bands["classification"].tolist() == [[2, 2, 2]]
        for name, values in original.bands.items():
            key = "model_classification" if name == "classification" else name
            np.testing.assert_array_equal(mapped.bands[key], values)

    @patch("luma_ge.classification.ee")
    def test_fractional_coverage_does_not_weight_classes(self, mock_ee):
        _, image, model = self._build_mock_training_setup(mock_ee)
        # Emulate fractional weights on both the probability and entropy sums.
        original = _FakeEEImage.reduce

        def reduce_partial(img, reducer):
            reduced = original(img, reducer)
            if reducer.kind == "sum" and reducer.weighted:
                return reduced.multiply(.5)
            return reduced

        with patch.object(_FakeEEImage, "reduce", reduce_partial):
            for uncertainty in (True, False):
                out = Generate_LULC().classify_with_model(
                    model, image, mode="soft", class_ids=[1, 2, 3],
                    include_uncertainty=uncertainty, include_entropy=True,
                )
                assert out.bands["entropy"][0, 0] == 73
                if uncertainty:
                    assert out.bands["confusion"][0, 0] == 50

    @patch("luma_ge.classification.ee")
    def test_default_backwards_compatibility_no_uncertainty_bands(self, mock_ee):
        train_fc, predictor_img, mock_trained = self._build_mock_training_setup(mock_ee)
        lulc = Generate_LULC()

        out_img, model_info = lulc.soft_classification(
            training_data=train_fc,
            class_property="class_id",
            image=predictor_img,
            mode="multiprobability",
            return_model=True,
        )

        assert out_img.band_names == ["prob_1", "prob_2", "prob_3", "classification", "confidence"]
        assert "confusion" not in out_img.band_names
        assert "runner_up" not in out_img.band_names
        assert "entropy" not in out_img.band_names
        assert set(model_info.keys()) == {"model", "class_ids", "prob_band_names", "prob_band_map", "mode"}
        assert model_info["model"] is mock_trained

    @patch("luma_ge.classification.ee")
    def test_include_uncertainty_and_optional_entropy_bands(self, mock_ee):
        train_fc, predictor_img, _ = self._build_mock_training_setup(mock_ee)
        scheme_df = pd.DataFrame([
            {"ID": 1, "Class Name": "Forest"},
            {"ID": 2, "Class Name": "Cropland"},
            {"ID": 3, "Class Name": "Urban"},
        ])
        lulc = Generate_LULC()

        # 1. include_uncertainty=True only -> adds confusion & runner_up
        out_unc, info_unc = lulc.soft_classification(
            training_data=train_fc,
            class_property="class_id",
            image=predictor_img,
            mode="multiprobability",
            return_model=True,
            class_names=scheme_df,
            include_uncertainty=True,
        )
        assert out_unc.band_names == [
            "prob_Forest", "prob_Cropland", "prob_Urban",
            "classification", "confidence", "confusion", "runner_up",
        ]
        assert info_unc["uncertainty_bands"] == ["confusion", "runner_up"]
        # px0 [70,20,10] -> conf=50, runner_up=2; px1 [50,50,0] -> conf=100, runner_up=2; px2 [20,30,50] -> conf=80, runner_up=2
        assert out_unc.bands["classification"].tolist() == [[1.0, 1.0, 3.0]]
        assert out_unc.bands["confusion"].tolist() == [[50.0, 100.0, 80.0]]
        assert out_unc.bands["runner_up"].tolist() == [[2.0, 2.0, 2.0]]

        # 2. include_uncertainty=True + include_entropy=True -> adds entropy too
        out_both, info_both = lulc.soft_classification(
            training_data=train_fc,
            class_property="class_id",
            image=predictor_img,
            mode="multiprobability",
            return_model=True,
            include_uncertainty=True,
            include_entropy=True,
        )
        assert out_both.band_names == [
            "prob_1", "prob_2", "prob_3",
            "classification", "confidence", "confusion", "runner_up", "entropy",
        ]
        assert info_both["uncertainty_bands"] == ["confusion", "runner_up", "entropy"]

        # 3. include_entropy=True alone (without include_uncertainty) -> adds entropy only
        out_ent, info_ent = lulc.soft_classification(
            training_data=train_fc,
            class_property="class_id",
            image=predictor_img,
            mode="multiprobability",
            return_model=True,
            include_uncertainty=False,
            include_entropy=True,
        )
        assert out_ent.band_names == [
            "prob_1", "prob_2", "prob_3", "classification", "confidence", "entropy",
        ]
        assert info_ent["uncertainty_bands"] == ["entropy"]

        # 4. include_final_map=False + include_uncertainty=True -> prob bands + confusion & runner_up
        out_no_final = lulc.soft_classification(
            training_data=train_fc,
            class_property="class_id",
            image=predictor_img,
            mode="multiprobability",
            include_final_map=False,
            include_uncertainty=True,
        )
        assert out_no_final.band_names == ["prob_1", "prob_2", "prob_3", "confusion", "runner_up"]

    @patch("luma_ge.classification.ee")
    def test_unsupported_modes_raise_clear_value_error(self, mock_ee):
        train_fc, predictor_img, mock_trained = self._build_mock_training_setup(mock_ee)
        lulc = Generate_LULC()

        with pytest.raises(ValueError, match="mode='multiprobability'"):
            lulc.soft_classification(
                training_data=train_fc,
                class_property="class_id",
                image=predictor_img,
                mode="ovr",
                include_uncertainty=True,
            )

        with pytest.raises(ValueError, match="mode='soft' or mode='multiprobability'"):
            lulc.classify_with_model(
                trained_model=mock_trained,
                image=predictor_img,
                mode="hard",
                include_uncertainty=True,
            )

    def test_classify_multitemporal_forwards_uncertainty_flags(self):
        lulc = Generate_LULC()
        ref_map = MagicMock()
        target_map = MagicMock()
        lulc.soft_classification = MagicMock(
            return_value=(ref_map, {"model": MagicMock(), "class_ids": [1, 2], "prob_band_map": {1: "prob_1", 2: "prob_2"}})
        )
        lulc.classify_with_model = MagicMock(return_value=target_map)
        lulc.get_feature_importance = MagicMock(return_value=pd.DataFrame())
        lulc.evaluate_model = MagicMock(return_value={"overall_accuracy": 0.9})

        lulc.classify_multitemporal(
            predictor_stacks={"t1": MagicMock(), "t2": MagicMock()},
            training_splits={"t2": (MagicMock(), MagicMock())},
            reference_period="t2",
            mode="model_transfer",
            classification_type="soft",
            soft_mode="multiprobability",
            include_uncertainty=True,
            include_entropy=True,
        )

        assert lulc.soft_classification.call_args.kwargs["include_uncertainty"] is True
        assert lulc.soft_classification.call_args.kwargs["include_entropy"] is True
        assert lulc.classify_with_model.call_args.kwargs["include_uncertainty"] is True
        assert lulc.classify_with_model.call_args.kwargs["include_entropy"] is True


# ---------------------------------------------------------------------------
# 4. Per-class wall-to-wall confusion summary tests
# ---------------------------------------------------------------------------

class TestSummarizeClassConfusion:
    @patch("luma_ge.classification.ee")
    def test_grouped_reduce_region_maps_names_and_sorts_descending(self, mock_ee):
        class _FakeFC:
            def geometry(self):
                return "aoi_geom"

        class _FakeImg:
            pass

        mock_ee.FeatureCollection = _FakeFC
        mock_ee.Image = _FakeImg

        mock_reducer_grouped = MagicMock(name="grouped_reducer")
        mock_ee.Reducer.mean.return_value.combine.return_value.group.return_value = mock_reducer_grouped
        mock_ee.Reducer.count.return_value = "count_reducer"

        combined_img = MagicMock(name="combined")
        combined_img.reduceRegion.return_value.getInfo.return_value = {
            "groups": [
                {"class_id": 1, "mean": 18.456, "count": 5000},
                {"class_id": 3, "mean": 62.129, "count": 1200},
                {"class_id": 2, "mean": 41.0, "count": 3000},
            ]
        }

        conf_band = MagicMock()
        conf_band.toFloat.return_value.rename.return_value.addBands.return_value = combined_img

        cls_band = MagicMock()
        cls_band.toInt.return_value.rename.return_value = "cls_band_renamed"

        img = _FakeImg()
        img.select = MagicMock(side_effect=lambda b: conf_band if b == "confusion" else cls_band)

        scheme_df = pd.DataFrame([
            {"ID": 1, "Class Name": "Forest"},
            {"ID": 2, "Class Name": "Cropland"},
            {"ID": 3, "Class Name": "Shrubland"},
        ])

        lulc = Generate_LULC()
        summary = lulc.summarize_class_confusion(
            classification_img=img,
            confusion_img=img,
            aoi=_FakeFC(),
            scale=30,
            class_names=scheme_df,
            tile_scale=8,
            max_pixels=5e8,
        )

        # Verify reducer construction and single reduceRegion safeguards
        mock_ee.Reducer.mean.return_value.combine.assert_called_once_with(
            reducer2="count_reducer", sharedInputs=True
        )
        mock_ee.Reducer.mean.return_value.combine.return_value.group.assert_called_once_with(
            groupField=1, groupName="class_id"
        )
        reduce_kwargs = combined_img.reduceRegion.call_args.kwargs
        assert reduce_kwargs["geometry"] == "aoi_geom"
        assert reduce_kwargs["scale"] == 30
        assert reduce_kwargs["bestEffort"] is True
        assert reduce_kwargs["tileScale"] == 8
        assert reduce_kwargs["maxPixels"] == 5e8

        mock_ee.Projection = MagicMock
        grid = MagicMock()
        lulc.summarize_class_confusion(img, img, _FakeFC(), analysis_projection=grid)
        explicit = combined_img.reduceRegion.call_args.kwargs
        mock_ee.Reducer.mean.return_value.unweighted.assert_called_once_with()
        assert explicit["crs"] is grid
        assert "scale" not in explicit
        assert explicit["bestEffort"] is False

        # Sorted descending by mean_confusion
        assert summary == [
            {"class_id": 3, "class_name": "Shrubland", "mean_confusion": 62.13, "pixel_count": 1200},
            {"class_id": 2, "class_name": "Cropland", "mean_confusion": 41.0, "pixel_count": 3000},
            {"class_id": 1, "class_name": "Forest", "mean_confusion": 18.46, "pixel_count": 5000},
        ]

    @patch("luma_ge.classification.ee")
    def test_handles_empty_reduction_and_fallback_class_names(self, mock_ee):
        class _FakeImg:
            pass

        mock_ee.FeatureCollection = type("FC", (), {})
        mock_ee.Image = _FakeImg

        combined_img = MagicMock()
        combined_img.reduceRegion.return_value.getInfo.return_value = None

        conf_band = MagicMock()
        conf_band.toFloat.return_value.rename.return_value.addBands.return_value = combined_img
        cls_band = MagicMock()
        cls_band.toInt.return_value.rename.return_value = "cls"

        img = _FakeImg()
        img.select = MagicMock(side_effect=lambda b: conf_band if b == "confusion" else cls_band)

        lulc = Generate_LULC()
        assert lulc.summarize_class_confusion(img, img, aoi="geom", scale=30) == []

        # Also check prefixed reducer keys and missing class_names fallback
        combined_img.reduceRegion.return_value.getInfo.return_value = {
            "groups": [{"class_id": 7, "confusion_mean": 33.333, "confusion_count": 42}]
        }
        res = lulc.summarize_class_confusion(img, img, aoi="geom", scale=30, class_names=None)
        assert res == [
            {"class_id": 7, "class_name": "Class 7", "mean_confusion": 33.33, "pixel_count": 42}
        ]

    @patch("luma_ge.classification.ee")
    def test_summarize_input_validation(self, mock_ee):
        class _FakeImg:
            pass

        mock_ee.Image = _FakeImg
        lulc = Generate_LULC()
        with pytest.raises(ValueError, match="classification_img"):
            lulc.summarize_class_confusion("bad", _FakeImg(), aoi="geom")
        with pytest.raises(ValueError, match="confusion_img"):
            lulc.summarize_class_confusion(_FakeImg(), "bad", aoi="geom")
        with pytest.raises(ValueError, match="scale"):
            lulc.summarize_class_confusion(_FakeImg(), _FakeImg(), aoi="geom", scale=0)


# ---------------------------------------------------------------------------
# 5. Compatibility with evaluate_model(..., is_multiprobability=True)
# ---------------------------------------------------------------------------

class TestEvaluateModelMultiprobabilityCompatibility:
    @patch("luma_ge.classification.ee")
    def test_evaluate_model_works_with_uncertainty_enabled_model_info(self, mock_ee):
        mock_test_fc = MagicMock()
        mock_classified_fc = MagicMock()
        mock_mapped_fc = MagicMock()
        mock_err_matrix = MagicMock()

        mock_test_fc.classify.return_value = mock_classified_fc
        mock_classified_fc.map.return_value = mock_mapped_fc
        mock_mapped_fc.errorMatrix.return_value = mock_err_matrix

        mock_err_matrix.accuracy.return_value.getInfo.return_value = 0.88
        mock_err_matrix.kappa.return_value.getInfo.return_value = 0.82
        mock_err_matrix.producersAccuracy.return_value.getInfo.return_value = [[0.0], [0.9], [0.85]]
        mock_err_matrix.consumersAccuracy.return_value.getInfo.return_value = [[0.0, 0.88, 0.87]]
        mock_err_matrix.array.return_value.getInfo.return_value = [[0, 0, 0], [0, 9, 1], [0, 1, 8]]
        mock_test_fc.aggregate_array.return_value.distinct.return_value.sort.return_value.getInfo.return_value = [1, 2]
        mock_mapped_fc.aggregate_array.return_value.distinct.return_value.sort.return_value.getInfo.return_value = [1, 2]

        lulc = Generate_LULC()
        metrics = lulc.evaluate_model(
            trained_model=MagicMock(),
            test_data=mock_test_fc,
            class_property="class_id",
            is_multiprobability=True,
            class_ids=[1, 2],
        )

        # Contract invariant: overall_accuracy stays on 0..1 scale
        assert metrics["overall_accuracy"] == pytest.approx(0.88)
        assert metrics["kappa"] == pytest.approx(0.82)
        assert metrics["actual_class_ids"] == [1, 2]
        assert metrics["predicted_class_ids"] == [1, 2]
