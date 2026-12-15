import unittest

from windows import compare, rows, total


def example(peak=2, free="", kind=""):
    return {
        "reported_peak": str(peak),
        "units": "µM",
        "kind": kind,
        "free_fraction": free,
    }


class TestWindows(unittest.TestCase):
    def test_mass_units(self):
        for units, peak in (("pg/mL", 400000), ("ng/mL", 400), ("µg/mL", 0.4)):
            self.assertAlmostEqual(
                total(dict(example(peak), units=units, parent_mass_g_mol="200")), 2.0
            )

    def test_bounds_never_confirm(self):
        self.assertEqual(
            compare(example(2, 0.5, "upper"), 1, 2)["exposure"], "bound below"
        )
        self.assertEqual(
            compare(example(2, 0.51, "upper"), 1, 2)["exposure"], "unresolved"
        )
        self.assertEqual(compare(example(2), 1, 2)["exposure"], "unresolved")
        self.assertEqual(compare(example(0.5), 1, 2)["exposure"], "total below")

    def test_interval(self):
        self.assertEqual(
            compare(example(2, 0.5, "estimate"), 1, 2)["exposure"], "estimate overlaps"
        )
        self.assertEqual(
            compare(example(2, 1, "estimate"), 1, 2)["exposure"], "estimate above"
        )
        with self.assertRaises(ValueError):
            compare(example(2, 2, "estimate"), 1, 2)

    def test_no_consistent_repeats(self):
        data = rows()
        self.assertTrue(data)
        self.assertFalse(any(r["all_profiles"] and r["replicated_both"] for r in data))
        for r in data:
            self.assertGreaterEqual(r["higher_uM"], 2 * r["lower_uM"])
            for level in ("lower", "higher"):
                self.assertGreater(float(r[level + "_score"]), r["gene_cutoff"])
                self.assertGreaterEqual(float(r[level + "_panel"]), 0.8)
