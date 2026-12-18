import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from luma_ge.comparison import export_map_raster


class ComparisonNoDataTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.grid = {
            "height": 2,
            "width": 2,
            "crs": "EPSG:4326",
            "transform": from_origin(0, 2, 1, 1),
        }
        self.aligned = {
            "a1": np.array([[1, 1], [2, 2]]),
            "a2": np.array([[1, 2], [1, 2]]),
            "valid": np.array([[True, True], [True, False]]),
            "grid": self.grid,
        }

    def test_modes_translate_excluded_pixels(self):
        custom = {
            "mode": "custom",
            "cat": np.array([[1, 2], [1, 0]]),
            "grid": self.grid,
            "labels": ["Excluded", "A", "B"],
            "colors": ["", "#112233", "#445566"],
        }
        for mode, kwargs, expected in [
            ("change", {"mode": "change", "aligned": self.aligned}, [[1, 2], [2, 99]]),
            ("class", {"mode": "class", "aligned": self.aligned, "class_id": 1}, [[2, 4], [3, 99]]),
            ("custom", custom, [[1, 2], [1, 99]]),
        ]:
            with self.subTest(mode=mode):
                tif, legend = export_map_raster(self.temp_dir.name, mode, nodata=99, **kwargs)
                with rasterio.open(tif) as src:
                    self.assertEqual(src.nodata, 99)
                    self.assertEqual(src.dtypes, ("uint8",))
                    np.testing.assert_array_equal(src.read(1), expected)
                    self.assertTrue(src.read(1, masked=True).mask[1, 1])
                self.assertNotIn(99, pd.read_csv(legend)["code"].tolist())

    def test_default_nodata_remains_zero(self):
        tif, _ = export_map_raster(self.temp_dir.name, "default", mode="change", aligned=self.aligned)
        with rasterio.open(tif) as src:
            self.assertEqual(src.nodata, 0)
            self.assertEqual(src.read(1)[1, 1], 0)

    def test_reject_invalid_codes_and_nodata_before_writing(self):
        base = dict(mode="custom", grid=self.grid, labels=["Excluded", "A", "B"],
                    colors=["", "#112233", "#445566"])
        for nodata in (-1, 256, 1, 2, 1.5, True):
            with self.subTest(nodata=nodata), self.assertRaises(ValueError):
                export_map_raster(self.temp_dir.name, "invalid", cat=np.zeros((2, 2)), nodata=nodata, **base)
        for cat in (
            np.array([[0, 256], [1, 2]]),
            np.array([[0, -1], [1, 2]]),
            np.array([[0, 1.5], [1, 2]]),
            np.array([[0, np.nan], [1, 2]]),
            np.array([[0, 3], [1, 2]]),
        ):
            with self.subTest(cat=cat), self.assertRaises(ValueError):
                export_map_raster(self.temp_dir.name, "invalid", cat=cat, **base)
        self.assertFalse((Path(self.temp_dir.name) / "invalid.tif").exists())


if __name__ == "__main__":
    unittest.main()
