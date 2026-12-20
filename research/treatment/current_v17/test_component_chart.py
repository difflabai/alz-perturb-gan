import unittest
import xml.etree.ElementTree as ET

import component_chart as c


class Chart(unittest.TestCase):
    def test_caption(self):
        rows = c.counts(*c.read())
        self.assertEqual(rows[3][1:3], c.EXPECTED[c.D])
        self.assertEqual(ET.fromstring(c.chart()).attrib["role"], "img")
        self.assertEqual(c.chart(), c.OUT.read_text())

    def test_unknown_is_not_failure(self):
        x, q = c.read()
        j = x.index[x.rule.eq("ParticleGAN") & x.result.eq("pass")][0]
        x.loc[j, "result"] = "unknown"
        with self.assertRaisesRegex(ValueError, "Changed control"):
            c.counts(x, q)

    def test_no_missing_slots(self):
        x, q = c.read()
        with self.assertRaisesRegex(ValueError, "Lost pick"):
            c.counts(x[~x.rule.eq("Starting winner")], q)
