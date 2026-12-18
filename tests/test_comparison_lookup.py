from io import StringIO
import unittest

import numpy as np
import pandas as pd

from luma_ge import comparison as c


class TestComparisonLookup(unittest.TestCase):
    def setUp(self):
        self.lookup = pd.DataFrame({"id": [30, 10, 70], "name": ["Palm", "Forest", "Water"]})
        self.a = np.array([10, 10, 10, 10, 30, 30, 70, 70])
        self.b = np.array([10, 10, 30, 30, 10, 30, 70, 30])
        self.valid = self.a > 0

    def matrix(self, lookup):
        aligned = dict(a1=self.a, a2=self.b, valid=self.valid, px_ha=0.01)
        return c.run_crosstab(aligned, lookup, 2020, 2025)["wide"]

    def csv_lookup(self, lookup):
        frame = lookup.rename(columns={"id": "ID", "name": "Land Cover Class"})
        return c.load_lookup_table(StringIO(frame.to_csv(index=False)))

    def test_unsorted_inputs(self):
        original = self.lookup.copy()
        for lookup in (self.lookup, self.csv_lookup(self.lookup)):
            matrix = self.matrix(lookup)
            self.assertEqual(list(matrix.columns), ["Forest", "Palm", "Water", "Total"])
            np.testing.assert_allclose(matrix.iloc[:3, :3], [[.02, .02, 0], [.01, .01, 0], [0, .01, .01]])
        pd.testing.assert_frame_equal(self.lookup, original)

    def test_invalid_inputs(self):
        for column, value, message in [
            ("id", 10, "Duplicate IDs"),
            ("id", 10.5, "integers"),
            ("name", " Forest ", "Duplicate names"),
            ("name", " ", "blank"),
        ]:
            lookup = self.lookup.astype(object)
            lookup.loc[0, column] = value
            model = c.lulc_comparison({2020: "a", 2025: "b"}, "aoi", lookup)
            for check in (self.matrix, self.csv_lookup, lambda _: model.load_inputs()):
                with self.subTest(column=column, value=value, check=check):
                    with self.assertRaisesRegex(ValueError, message):
                        check(lookup)

    def test_unsorted_time_series(self):
        aligned = dict(years=[2020], arrays={2020: self.a}, valid_by_year={2020: self.valid}, px_ha=.01)
        result = c.compute_area_timeseries(aligned, self.lookup)
        np.testing.assert_allclose(result.set_index("id").loc[[10, 30, 70], "2020_ha"], [.04, .02, .02])
