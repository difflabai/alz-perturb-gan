"""Ensure replication, controls and drug identities survive publication."""

import unittest
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from donor_chart import chart
from donor_io import BASE, KEYS, MODELS, PANELS, read, study, validate
from measure import opposition
from rank import spearman
from review import count_calls, grouped, nearest


class Tests(unittest.TestCase):
    def test_locked(self):
        validate()
        s = read("planned.csv")
        self.assertFalse(s.duplicated(KEYS).any())
        self.assertTrue((s.level > 0).all())
        self.assertTrue(s[s.screen == "OP3"].match.eq("full structure").all())
        self.assertTrue(s[s.screen == "GSE119291"].match.str.startswith("name").all())
        for screen in s.screen.unique():
            a = read(screen + "_scores.csv.gz")
            used = a[a.kind != "vehicle"][["drug", "level"]].drop_duplicates()
            self.assertTrue(used.level.gt(0).all())
            self.assertEqual(
                len(used), len(used.merge(s[s.screen == screen], on=["drug", "level"]))
            )

    def test_correlation(self):
        v = np.arange(801, dtype=float)
        v[-1] = np.nan
        np.testing.assert_allclose(opposition(np.stack([v, -v]), v), [-1, 1])
        with self.assertRaises(ValueError):
            opposition(v[None, :-2], v[:-2])
        with self.assertRaises(ValueError):
            count_calls([np.nan], 0)
        self.assertEqual(count_calls([0, 0.05, 0.051], 0.05)["above"], 1)

    def test_tied_ranks(self):
        x = np.array([[1, 1, 3, 4.0], [0, 1, 2, 3.0]])
        y = np.array([[2, 2, 6, 7.0], [9, 8, 7, 6.0]])
        np.testing.assert_allclose(spearman(x, y), [1, -1])

    def test_nearby(self):
        self.assertIsNone(nearest(1, [], 2))
        self.assertEqual(nearest(1, [2, 0.5], 2), 0.5)
        self.assertIsNone(nearest(1, [2.0001], 2))
        self.assertFalse(read("proposed.csv").both.any())

    def test_repeated_cells_do_not_add_donors(self):
        x = pd.DataFrame(
            {
                "id": ["a", "b", "c", "d"],
                "unit": [1, 1, 2, 3],
                "plate": [1, 1, 2, 3],
                "panel": "myeloid",
                "key": "x",
                "screen": "OP3",
                "level": 1.0,
                "genes": 900,
                "variant": "main",
                "relative_share": 1.0,
                "direct": [0.0, 0.1, 0.1, 0.2],
                "particle": 0.2,
            }
        )
        r = grouped(x, 0.05).iloc[0]
        self.assertEqual((r.units, r.wells, r.above, r.pg_above), (3, 4, 2, 3))
        self.assertFalse(r.all_above)
        self.assertFalse(grouped(x.iloc[:3], 0.01).iloc[0].enough)
        x.loc[1, "id"] = "a"
        with self.assertRaises(ValueError):
            grouped(x, 0.05)

    def test_eligible_lab_results(self):
        site = study()
        n, miss, cleared, blood = {
            "copd": (25, 19, 2, 3),
            "osteo": (35, 20, 2, 6),
            "alz": (21, 20, 0, 5),
        }[site]
        s = read("coverage.csv").set_index("panel").loc[PANELS[site]]
        self.assertEqual(
            (s.eligible, s.incomplete, s.cleared, s.under), (n, miss, cleared, blood)
        )
        self.assertEqual((s.cleared_under, s.follow), (0, 0))
        self.assertEqual(s.incomplete_under, {"copd": 1, "osteo": 0, "alz": 5}[site])
        if site == "copd":
            a = read("levels.csv")
            self.assertFalse(a[a.primary].repeated.eq(True).any())

    def test_layout(self):
        a = read("layout.csv")
        self.assertEqual(len(a), 141)
        self.assertEqual(sum(a.units == 3), 121)
        hits = a[a.direct_count == 3]
        self.assertEqual(len(hits), {"copd": 1, "osteo": 5, "alz": 0}[study()])
        self.assertTrue(hits.adjusted_count.eq(3).all())
        wells = read("layout_wells.csv.gz")
        self.assertFalse(wells.duplicated(["unit", "drug"]).any())
        self.assertTrue(wells[wells.cells.isna()].direct.isna().all())

    def test_model_panel(self):
        q = read("comparison_set.csv")
        p = read("planned.csv")
        low = p[p.primary].groupby("key")["level"].min()
        np.testing.assert_array_equal(low.loc[q.key], q.level)
        t = read("models.csv").query("analysis=='shared'")
        self.assertEqual(set(t.method), set(MODELS))
        self.assertTrue(t.drugs.eq(sum(q.use == "shared")).all())
        self.assertTrue(t.found_under.eq(0).all())
        self.assertEqual(t[t.method == "Regression"].common_with_regression.item(), 10)
        z = read("order.csv.gz").query("analysis=='shared'")
        for _, v in z.groupby("method"):
            self.assertEqual(set(v.key), set(q[q.use == "shared"].key))
            self.assertTrue(v.score.is_monotonic_decreasing)

    def test_page(self):
        doc = BASE.parents[2] / "docs"
        self.assertEqual((doc / "donors.svg").read_text(), chart())
        ET.fromstring(chart())
        for dest, src in [
            ("donor-models.csv", "models.csv"),
            ("donors.csv", "levels.csv"),
        ]:
            self.assertEqual((doc / dest).read_bytes(), (BASE / src).read_bytes())
        body = (doc / "index.html").read_text()
        self.assertEqual(
            body.count('data-donors="1"'), {"copd": 25, "osteo": 35, "alz": 21}[study()]
        )
        self.assertEqual(body.count('id="donor-check"'), 1)

    @unittest.skipUnless(study() == "alz", "independent neurons only")
    def test_shared_neuron_controls(self):
        f = read("neuron_pairs.csv")
        self.assertEqual((len(f), f.vehicle.nunique(), f.line.nunique()), (26, 10, 2))
        self.assertEqual((f.above.sum(), f.pg_above.sum()), (0, 0))
        x = f[f.level == 1]
        self.assertEqual((len(x), x.direct.gt(0).sum()), (8, 1))

    @unittest.skipUnless(study() == "osteo", "bone trial audit only")
    def test_overlap_is_bounded(self):
        from reports import LARGE, bound, difference

        t = read("terms.csv")
        f = t[t.trial == LARGE]
        self.assertEqual(bound(f[f.role == "pitavastatin"]), (43, 63, 3888))
        self.assertEqual(bound(f[f.role == "comparator"]), (50, 64, 3881))
        p, l, h = difference(43, 3888, 50, 3881)
        self.assertTrue(l < p < 0 < h)
        with self.assertRaises(ValueError):
            bound(pd.concat([f, f]))
        studies = read("registry.csv")
        self.assertEqual(sum(studies.results), 31)
        self.assertEqual(sum(studies.comparison == "another statin"), 10)
        self.assertEqual(
            sum(
                (studies.comparison == "another statin") & (studies.fracture_labels > 0)
            ),
            3,
        )

    @unittest.skipUnless(study() == "osteo", "bone identity")
    def test_geometry(self):
        f = read("identity.csv").set_index("id")
        self.assertFalse(f.at["BRD-K75958547", "full_match"])
        self.assertTrue(f.at["BRD-K30097969", "full_match"])
        self.assertTrue(read("pitavastatin.csv").multiple.gt(850).all())
        q = (
            read("other_summary.csv")
            .query('drug=="Pitavastatin Calcium"')
            .set_index("panel")
        )
        self.assertEqual(
            (
                q.at["myeloid", "passed"],
                q.at["T", "passed"],
                q.at["myeloid50", "donors"],
            ),
            (3, 2, 2),
        )


if __name__ == "__main__":
    unittest.main()
