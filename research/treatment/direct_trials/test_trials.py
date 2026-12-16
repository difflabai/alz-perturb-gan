"""Review boundaries and the published counts."""

import unittest

from guide import guide
from inventory import HOME, match, rows
from trials import check_pair, checked_review, coverage, summarize, unique


class TrialTests(unittest.TestCase):
    def test_words_and_other_names(self):
        words = {"a": {"melatonin"}, "b": {"ab"}, "c": {"foo bar"}}
        self.assertEqual(
            list(match([{"name": "melatonins", "type": "DRUG"}], words)), []
        )
        self.assertEqual(
            list(match([{"name": "melatonin", "type": "DEVICE"}], words)), []
        )
        self.assertEqual(
            list(
                match(
                    [
                        {
                            "name": "ab",
                            "type": "DRUG",
                            "otherNames": ["foo", "bar", "Melatonin 1"],
                        }
                    ],
                    words,
                )
            ),
            [("a", "alias", "melatonin")],
        )
        self.assertEqual(
            list(
                match(
                    [{"name": "foo-bar (additional ingredients)", "type": "DRUG"}],
                    words,
                )
            ),
            [("c", "name", "foo bar")],
        )

    def test_no_repeated_link(self):
        with self.assertRaises(ValueError):
            unique([{"k": "x"}, {"k": "x"}], ["k"])

    def test_both_groups_same_measure(self):
        link = {
            "design": "add-on",
            "population": "A",
            "question": "score",
            "trial": "n",
            "name": "x",
            "with_group": "T",
            "comparison_group": "P",
            "outcome": "2",
        }
        row = {
            "group": "T",
            "outcome": "2",
            "section": "1",
            "category": "1",
            "time": "week 4",
            "value": "0",
            "section_n": "1 Participants",
            "outcome_n": "9 Participants",
        }
        second = {**row, "group": "P"}
        check_pair(link, [row, second])
        for patch in [
            {"section": "2"},
            {"category": "2"},
            {"outcome": "3"},
            {"value": "NA"},
            {"value": ""},
            {"value": "NaN"},
            {"time": "at baseline"},
            {"section_n": "0 Participants"},
            {"group": "T"},
        ]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                check_pair(link, [row, {**second, **patch}])
        for patch in [
            {"with_group": "P"},
            {"design": "pooled"},
            {"design": "shared"},
            {"design": "alternative"},
        ]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                check_pair({**link, **patch}, [row, second])

    def test_review_totals(self):
        _, panel, links, by_key = checked_review()
        self.assertEqual(len(panel), 193)
        self.assertEqual(len(links), 64)
        self.assertEqual(len(by_key), 27)
        self.assertEqual(
            sum(int(r["condition_search"]) for r in rows(HOME / "search.csv")), 469
        )
        self.assertEqual(
            sum(int(r["primary"]) for r in rows(HOME / "records.csv")), 178
        )
        self.assertEqual(len({r["trial"] for r in links}), 60)
        self.assertEqual(len({r["trial"] for r in links if r["focus"] == "1"}), 16)
        judged = [r for r in links if r["counted"]]
        self.assertEqual(len(judged), 40)
        self.assertEqual(len({r["trial"] for r in judged}), 39)
        self.assertEqual(sum(r["design"] == "add-on" for r in judged), 4)
        self.assertEqual(sum(r["earlier"] == "0" for r in judged), 20)
        still_open = [r for r in judged if r["lab"] == "Too little data"]
        self.assertEqual(len({r["key"] for r in still_open}), 20)
        self.assertEqual(
            len({r["key"] for r in still_open if r["first_link"] == "1"}), 8
        )
        check = {r["method"]: r for r in coverage(panel, summarize(panel, by_key))}
        self.assertEqual(len(check), 35)
        self.assertEqual(check["Full medicine list"]["comparison"], 21)
        self.assertEqual(check["All distinct picks"]["medicines"], 90)
        self.assertEqual(check["All distinct picks"]["comparison"], 10)
        self.assertEqual(check["ParticleGAN"]["comparison"], 1)
        self.assertEqual(check["ParticleGAN repeat"]["comparison"], 2)
        self.assertEqual(check["CellGemma drug"]["comparison"], 1)
        self.assertEqual(check["Fingerprint"]["comparison"], 1)
        self.assertEqual((HOME / "GUIDE.md").read_bytes(), guide())

    def test_independent_questions(self):
        _, _, links, _ = checked_review()
        studies = [r for r in links if r["name"] == "prazosin"]
        self.assertEqual(len(studies), 3)
        self.assertEqual({r["question"] for r in studies}, {"Agitation"})
        self.assertEqual(
            {r["outcome"] for r in links if r["name"] == "pioglitazone"}, {"2"}
        )
        pilot = [r for r in rows(HOME / "measures.csv") if r["trial"] == "NCT00620191"]
        self.assertEqual([float(r["value"]) for r in pilot], [5.7, 9.4, -1.98, 0])
        self.assertEqual(
            {r["with_group"] for r in links if r["name"] == "metformin"}, {"OG001"}
        )


if __name__ == "__main__":
    unittest.main()
