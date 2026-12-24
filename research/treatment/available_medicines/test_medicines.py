"""Adversarial data-free fixtures and offline replay of the aggregate results."""

import contextlib
import io
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import appraise
import counts
import crosscheck
import extract
import freedom
import labels
import market
import notices
import pressure
import registry
import screen
import verify


class Differences(unittest.TestCase):
    def test_independent_known_result(self):
        d, lo, hi = counts.difference(317, 558, 380, 559)
        self.assertEqual([round(v, 2) for v in [d, lo, hi]], [-11.17, -16.75, -5.49])

    def test_reverse(self):
        for x, n, y, m in [
            (0, 10, 0, 37),
            (50, 50, 0, 100),
            (7, 29, 13, 55),
            (1, 1, 1, 1),
        ]:
            d, l, h = counts.difference(x, n, y, m)
            a, b, c = counts.difference(y, m, x, n)
            for p, q in zip((d, l, h), (-a, -c, -b), strict=True):
                self.assertAlmostEqual(p, q)
            self.assertTrue(-100 <= l <= d <= h <= 100)

    def test_zero_is_uncertain(self):
        d, lo, hi = counts.difference(0, 19, 0, 19)
        self.assertEqual(d, 0)
        self.assertTrue(lo < 0 < hi)

    def test_reject_invalid_risk(self):
        for x, n in [(0, 0), (-1, 100), (4, 3), (2.0, 3), (True, 3), (0, False)]:
            with self.assertRaises(ValueError):
                counts.difference(x, n, 1, 5)
        with self.assertRaises(ValueError):
            counts.bounds(0, 5, 1, 6, 4, 7)
        with self.assertRaises(ValueError):
            verify.check_risk({**counts.risk(1, 20, 2, 20), "difference_pp": 5})

    def test_exclusions_match_enumeration(self):
        for a, b in [(5, 6), (6, 9), (11, 12)]:
            vals = [
                100 * ((1 + i) / a - (2 + j) / b)
                for i in range(a - 5 + 1)
                for j in range(b - 6 + 1)
            ]
            self.assertEqual(counts.bounds(1, 5, 2, 6, a, b), (min(vals), max(vals)))

    def test_excluded_site(self):
        data = appraise.index(registry.read_csv(verify.DATA / "records.csv"))
        rows = {
            r["endpoint"]: r for r in freedom.compare(data) if r["basis"] == "registry"
        }
        self.assertLess(rows["nonvertebral"]["exclusion_max_pp"], 0)
        self.assertGreater(rows["hip"]["exclusion_max_pp"], 0)
        self.assertEqual(
            rows["hip"]["extra_treated_events_to_erase_point_if_no_extra_control"], 17
        )
        data["freedom", "hip"]["treated"] = 28
        with self.assertRaises(ValueError):
            list(freedom.compare(data))


class Trial(unittest.TestCase):
    def setUp(self):
        self.groups = [{"id": "b"}, {"id": "a"}]
        self.metric = {
            "type": "PRIMARY",
            "groups": self.groups,
            "unitOfMeasure": "Participants",
            "classes": [
                {
                    "categories": [
                        {
                            "measurements": [
                                {"groupId": "a", "value": "4"},
                                {"groupId": "b", "value": "1"},
                            ]
                        }
                    ]
                }
            ],
            "denoms": self.denoms(27, 21),
            "analyses": [{"groupIds": ["a", "b"], "paramValue": "1.23"}],
        }
        self.source = {"outcomeMeasuresModule": {"outcomeMeasures": [self.metric]}}
        self.spec = {
            "index": "0",
            "stratum": "0",
            "comparison": "exp",
            "endpoint": "risk",
            "measure": "people",
            "analysis": "0",
        }
        self.cat = self.metric["classes"][0]["categories"][0]

    @staticmethod
    def denoms(a, b):
        return [
            {
                "units": "Participants",
                "counts": [
                    {"groupId": "b", "value": str(b)},
                    {"groupId": "a", "value": str(a)},
                ],
            }
        ]

    def result(self):
        return extract.outcome(self.source, {"outcome": "1:0"}, self.spec)

    def test_visit_specific_denominator(self):
        self.metric["classes"][0]["denoms"] = self.denoms(20, 20)
        self.assertEqual(self.result()["denominator"], "stratum")
        self.cat["denoms"] = self.denoms(7, 8)
        row = self.result()
        self.assertEqual(appraise.arms(row), (4, 7, 1, 8))
        self.assertEqual(row["denominator"], "category")

    def test_reordered_groups(self):
        self.assertEqual(appraise.arms(self.result()), (4, 27, 1, 21))
        self.cat["measurements"].reverse()
        self.assertEqual(appraise.arms(self.result()), (4, 27, 1, 21))
        self.cat["measurements"][0]["groupId"] = "a"
        with self.assertRaises(ValueError):
            self.result()

    def test_independent_arms_required(self):
        for indices in ["1:1", "0", "-1:0"]:
            with self.assertRaises(ValueError):
                extract.pair(self.groups, indices)
        with self.assertRaises(ValueError):
            extract.pair([self.groups[0]] * 2, "0:1")
        self.metric["analyses"][0]["groupIds"] = ["c", "a"]
        with self.assertRaises(ValueError):
            self.result()

    def test_ambiguous_counts(self):
        self.metric["denoms"] *= 2
        with self.assertRaises(ValueError):
            self.result()
        self.metric["denoms"] = []
        with self.assertRaises(ValueError):
            self.result()
        self.metric["denoms"] = self.denoms(9, 10)
        self.metric["classes"][0]["categories"] *= 2
        with self.assertRaises(ValueError):
            self.result()

    def test_no_person_count_from_percent_or_events(self):
        for s in ["Percent", "Events", "Fractures"]:
            self.metric["unitOfMeasure"] = s
            with self.assertRaises(ValueError):
                self.result()
        self.spec["measure"] = "events"
        r = self.result()
        self.assertEqual(r["arm_subtraction"], 3)
        self.assertNotIn("difference_pp", r)

    def test_harms_use_affected_and_verify_term(self):
        ev = {
            "term": "Nausea",
            "stats": [
                {"groupId": "b", "numAffected": 1, "numAtRisk": 30, "numEvents": 7},
                {"groupId": "a", "numAffected": 2, "numAtRisk": 35, "numEvents": 11},
            ],
        }
        d = {"adverseEventsModule": {"eventGroups": self.groups, "seriousEvents": [ev]}}
        spec = {**self.spec, "source": "serious", "label": "nausea"}
        self.assertEqual(
            appraise.arms(extract.adverse_event(d, {"events": "1:0"}, spec)),
            (2, 35, 1, 30),
        )
        ev["term"] = "Dizziness"
        with self.assertRaises(ValueError):
            extract.adverse_event(d, {"events": "1:0"}, spec)

    def test_omitted_mortality_stays_unknown(self):
        events = [
            {"id": k, "seriousNumAffected": 0, "seriousNumAtRisk": 20}
            for k in ("a", "b")
        ]
        events[0].update(deathsNumAffected=1, deathsNumAtRisk=20)
        a = list(
            extract.safety_data(
                {"adverseEventsModule": {"eventGroups": events}},
                {"events": "0:1", "flow": ""},
            )
        )
        self.assertEqual([k for k, *_ in a], ["serious"])
        self.assertEqual(a[0][2]["difference_pp"], 0)


class Sources(unittest.TestCase):
    def test_aliases_and_outcomes(self):
        study = {
            "protocolSection": {
                "armsInterventionsModule": {
                    "interventions": [
                        {
                            "name": "Aricept",
                            "otherNames": [
                                "ZOcor",
                                "acetyl cysteine",
                                "fakeNAC",
                                "notlithium",
                            ],
                        }
                    ]
                }
            }
        }
        self.assertEqual(
            screen.panel(study), ["acetylcysteine", "donepezil", "simvastatin"]
        )
        self.assertEqual(
            screen.match_endpoint("Exacerbation hospitalization", ["copd"]), ["flare"]
        )
        self.assertEqual(screen.match_endpoint("Fracture risk", ["ad"]), [])
        self.assertEqual(screen.match_endpoint("ADCS-ADL", ["ad", "mci"]), ["function"])
        self.assertEqual(screen.match_endpoint("ADCS-ADL", ["bone"]), [])

    def test_duplicate_and_retrieval_identity(self):
        with self.assertRaises(ValueError):
            verify.unique([{"id": "A"}] * 2, "id")
        with self.assertRaises(ValueError):
            appraise.index([{"comparison": "c", "endpoint": "y"}] * 2)
        r = {
            "protocolSection": {
                "identificationModule": {"nctId": "NCT12345678"},
                "designModule": {},
                "statusModule": {"lastUpdatePostDateStruct": {"date": "2025-02-07"}},
            }
        }
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            registry.archive(p, r)
            t = {**r, "resultsSection": {"revised": 1}}
            with self.assertRaises(ValueError):
                registry.archive(p, t)
            self.assertEqual(registry.load(p, "NCT12345678"), r)
            with self.assertRaises(ValueError):
                registry.load(p, "../other")
        self.assertEqual(
            registry.digest({"a": 1, "b": 2}), registry.digest({"b": 2, "a": 1})
        )

    def test_package_normalization(self):
        for a, b in [
            ("1234-4567-89", "01234456789"),
            ("12345-123-90", "12345012390"),
            ("98700-0012-3", "98700001203"),
            ("98700-0012-03", "98700001203"),
        ]:
            self.assertEqual(market.normalize(a), b)
        for code in ["1234567890", "12345678901", "0123-12-42", "999999-234-11"]:
            self.assertIsNone(market.normalize(code))
        self.assertFalse(market.active({"sample": True}))
        self.assertFalse(market.active({"marketing_end_date": market.DAY}))
        self.assertFalse(market.active({"marketing_start_date": "20310623"}))

    def test_mismatched_label(self):
        record = {"application": "X", "label_set": "abc", "package": "A"}
        doc = {
            "set_id": "abc",
            "openfda": {"package_ndc": ["A"], "application_number": ["X"]},
            "adverse_reactions": [],
            "indications_and_usage": [],
        }
        labels.verify(record, doc)
        for k in record:
            with self.assertRaises(ValueError):
                labels.verify({**record, k: "bad"}, doc)

    def test_union_of_adverse_event_counts(self):
        other = {"treated": "3", "control": "2", "n_treated": "10", "n_control": "5"}
        serious = {**other, "treated": "1", "control": "0"}
        for count in [2, 3, 4, 5]:
            _, _, status = crosscheck.compare(
                [[Decimal(count)], [Decimal(2)]], other, "overlap", serious
            )
            self.assertEqual(
                status, "compatible_union" if count in [3, 4] else "different"
            )
        with self.assertRaises(ValueError):
            crosscheck.compare(
                [[4], [2]], other, "overlap", {**serious, "n_treated": "20"}
            )
        self.assertEqual(
            crosscheck.numbers(ET.fromstring("<td>−1.2 (0.1–0.5)</td>")),
            [Decimal("-1.2"), Decimal("0.1"), Decimal("0.5")],
        )

    def test_notice_matches_both_keys_once(self):
        a = [{"study": "trial", "pmid": "222", "doi": "10.9/example"}]
        item = {
            "OriginalPaperDOI": "HTTPS://doi.org/10.9/Example",
            "OriginalPaperPubMedID": "222",
            "RetractionNature": "Correction",
            "Record ID": "4",
        }
        for key in ["OriginalPaperDOI", "OriginalPaperPubMedID", None]:
            row = {**item, key: ""} if key else item
            c, h = notices.compare(a, [row])
            self.assertEqual(c["Correction"], 1)
            self.assertEqual(h, [("trial", "Correction", "4")])

    def test_unbalanced_strata_rejected(self):
        data = extract.tsv("crhcp.tsv")
        with self.assertRaises(ValueError):
            list(pressure.by_partition(data[:-1]))
        cases = list(pressure.alive_scenarios(data))
        self.assertGreater(cases[-2]["difference_pp"], 0)
        self.assertLess(cases[-1]["difference_pp"], 0)

    def test_replay_without_network(self):
        with (
            patch(
                "socket.socket",
                side_effect=AssertionError("offline replay attempted network"),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            verify.run()


if __name__ == "__main__":
    unittest.main()
