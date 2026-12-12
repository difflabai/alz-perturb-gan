import unittest

import numpy as np
import pandas as pd

from genotype import alignment, compare, measured
from ranking import panel


class AlleleTests(unittest.TestCase):
    def test_fold_changes(self):
        d = pd.DataFrame(
            {
                "gene_symbol": ["Y", "Y", "Z", None, "M", "W"],
                "log2FoldChange": [1.0, -1.0, 0.0, 3.0, np.inf, np.nan],
                "padj": [0.0, 1.0, 1.0, 1.0, 0.0, 0.0],
            }
        )
        self.assertEqual(measured(d).to_dict(), {"Y": 0.0, "Z": 0.0})

    def test_cosine(self):
        d = pd.DataFrame(
            {"x": [0.0, 3.0, 4.0], "y": [10.0, -3.0, -4.0]}, index=["c", "a", "b"]
        )
        m = pd.Series([4.0, 3.0, 98.0], index=["b", "a", "g"])
        s, n = alignment(d, m)
        self.assertEqual(n, 2)
        np.testing.assert_allclose(s, [1.0, -1.0])
        with self.assertRaises(AssertionError):
            alignment(d * 0, m)

    def test_orientation(self):
        ref = pd.Series([1.0, -2.0], index=["r", "s"])
        d = pd.DataFrame({f"fold{i}_{n}": ref for i in range(3) for n in panel().index})
        x, _, z = compare(d, ref, lambda *_: {"case_minus_control": -ref})
        np.testing.assert_allclose(x, 1.0)
        np.testing.assert_allclose(z.toward_control, 1.0)


if __name__ == "__main__":
    unittest.main()
