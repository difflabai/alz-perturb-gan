"""Check the reported counts against measured and held entries."""

import unittest
import xml.etree.ElementTree as ET

import three_chart as c


class TestChart(unittest.TestCase):
    def test_frozen_totals(self):
        r = c.counts(*c.read())
        self.assertEqual([a for a, _, _ in r], [n for _, n in c.ROWS])
        self.assertEqual(
            r[4][1:], {"copd": (0, 0), "osteo": (5, 0), "alz": (11, 6)}[c.D]
        )
        self.assertEqual(ET.fromstring(c.chart()).attrib["role"], "img")
        self.assertEqual(c.chart(), c.OUT.read_text())

    def test_one_drug_per_position(self):
        t, u, x = c.read()
        j = t.index[t.rule.eq("ParticleGAN")][:2]
        t.loc[j[1], "key"] = t.loc[j[0], "key"]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            c.counts(t, u, x)

    def test_missing_denominator(self):
        t, u, x = c.read()
        with self.assertRaisesRegex(ValueError, "readings"):
            c.counts(t, u, x.iloc[:-1])

    def test_inconsistent_summary(self):
        t, u, x = c.read()
        u.loc["ParticleGAN", "hits"] += 1
        with self.assertRaisesRegex(ValueError, "disagrees"):
            c.counts(t, u, x)
