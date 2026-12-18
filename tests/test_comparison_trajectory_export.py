import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from luma_ge.comparison import lulc_comparison


class TestTrajectoryExport(unittest.TestCase):
    def test_round_trip(self):
        lookup = pd.DataFrame({"id": [4, 7], "name": ["Kebun Campur", "Sawah"]})
        model = lulc_comparison({2015: "a", 2025: "b"}, "aoi", lookup)
        self.assertIsNone(model.compute_trajectories({}))
        self.assertIsNone(model.export_trajectory(None))
        transform = from_origin(500000, 9700020, 10, 10)
        model.lookup = lookup
        model.aligned = dict(
            a1=np.array([[4, 7], [7, 4]]),
            a2=np.array([[7, 4], [7, 7]]),
            valid=np.array([[True, True], [True, False]]),
            grid=dict(width=2, height=2, crs="EPSG:32748", transform=transform),
        )
        groups = {"Paddy Field Expansion": {"transitions": [(4, 7)], "color": "#fffd00"}}
        result = model.compute_trajectories(groups)
        with tempfile.TemporaryDirectory() as folder:
            tif, legend, mapping = model.export_trajectory(result, folder, nodata=255)
            self.assertEqual(len(list(Path(folder).iterdir())), 3)
            with rasterio.open(tif) as ds:
                self.assertEqual(ds.transform, transform)
                self.assertEqual(ds.crs.to_epsg(), 32748)
                self.assertEqual(ds.nodata, 255)
                np.testing.assert_array_equal(ds.read(1), [[2, 1], [1, 255]])
                self.assertEqual(ds.read(1, masked=True).count(), 3)
            labels = pd.read_csv(legend).set_index("code")
            rules = pd.read_csv(mapping).set_index(["from_id", "to_id"])
            self.assertEqual(rules["code"].to_dict(), {(4, 7): 2, (7, 4): 1, (7, 7): 1})
            self.assertEqual(labels.loc[2, "label"], "Paddy Field Expansion")
            for row in rules.itertuples():
                self.assertEqual(row.label, labels.loc[row.code, "label"])
                self.assertEqual(row.color, labels.loc[row.code, "color"])
