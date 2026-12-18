import unittest

import numpy as np
import pandas as pd

from luma_ge.trajectory import build_trajectory


class TestTrajectory(unittest.TestCase):
    def setUp(self):
        self.lookup = pd.DataFrame({"id": [1, 2, 3], "name": ["Forest", "Crop", "Water"]})
        self.pair = dict(
            a1=np.array([[1, 1, 2, 99]]),
            a2=np.array([[1, 2, 3, 99]]),
            valid=np.array([[True, True, True, False]]),
        )
        self.groups = {
            "Stable": {"transitions": [(1, 1)], "color": "#123456"},
            "Conversion": {"transitions": [(1, 2), (3, 1)]},
        }

    def test_map_and_mapping(self):
        result = build_trajectory(self.pair, self.lookup, self.groups)
        np.testing.assert_array_equal(result["cat"], [[2, 3, 1, 0]])
        self.assertEqual(result["cat"].dtype, np.uint8)
        self.assertEqual(result["labels"], ["Excluded", "Other transitions", "Stable", "Conversion"])
        mapping = result["mapping"].set_index(["from_id", "to_id"])
        self.assertEqual(mapping.loc[(3, 1), "label"], "Conversion")
        self.assertEqual(mapping.loc[(2, 3), "label"], "Other transitions")
        self.assertEqual(mapping.loc[(1, 1), "color"], "#123456")

    def test_disabled(self):
        for groups in (None, {}):
            self.assertIsNone(build_trajectory(self.pair, self.lookup, groups))

    def test_conflict(self):
        self.groups["Conflict"] = {"transitions": [(1, 1)]}
        with self.assertRaisesRegex(ValueError, "Forest.*Stable.*Conflict"):
            build_trajectory(self.pair, self.lookup, self.groups)

    def test_unknown_and_capacity(self):
        with self.assertRaisesRegex(ValueError, "unknown class IDs"):
            build_trajectory(self.pair, self.lookup, {"Bad": {"transitions": [(1, 9)]}})
        groups = {str(i): {"transitions": []} for i in range(255)}
        with self.assertRaisesRegex(ValueError, "254"):
            build_trajectory(self.pair, self.lookup, groups)

    def test_invalid_observed(self):
        self.pair["valid"][0, 3] = True
        with self.assertRaisesRegex(ValueError, "Observed transition"):
            build_trajectory(self.pair, self.lookup, self.groups)


if __name__ == "__main__":
    unittest.main()
