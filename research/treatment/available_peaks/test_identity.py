"""Regression checks for the drug form review. No chemistry toolkit required."""

import csv
import unittest

from collisions import split
from history import effects, exact, status
from replay_names import validate
from roster import HERE, ROOT, STUDY, cohort, index, read

EXPECTED = {
    # IDs, supported, missed decisions retained, action needed, missing comparisons, changed,
    # apparent pairs by name/any, ambiguous registry inputs, links removed
    "copd": (540, 33, 5, 3, 361, 1, 7, 10, 85, 49),
    "osteo": (329, 15, 4, 1, 168, 0, 0, 0, 56, 41),
    "alz": (200, 15, 1, 2, 183, 0, 0, 0, 0, 0),
}


def local(x):
    return read("available_peaks/" + x + ".csv")


class Material(unittest.TestCase):
    def test_no_guessing(self):
        record = {"posted": "A", "original": "A", "calculated": "B", "parent": "B"}
        old = {
            "posted": "A",
            "calculated": "A",
            "parent": "A",
            "delta": "backslashes lost",
        }
        self.assertEqual("missing cross-check", status(record, [], "A"))
        self.assertEqual("supported by earlier structure", status(record, [old], "A"))
        self.assertEqual(
            "different form", status(dict(record, original="B"), [old], "B")
        )
        for bad in [
            dict(old, delta="other"),
            dict(old, calculated="B"),
            dict(old, posted="B"),
            dict(old, parent="B"),
        ]:
            self.assertEqual("unresolved fields", status(record, [old, bad], "A"))
        with self.assertRaises(ValueError):
            status(record, [old], "B")

    def test_counts(self):
        m = local("material")
        index(m, "key", "pert_id")
        a = local("adjustments")
        b = local("false_coverage")
        c = local("current")
        h = local("after_names")
        self.assertEqual({r["key"] for r in m}, index(b).keys())
        self.assertEqual({r["key"] for r in m}, index(a).keys())
        kept = [r for r in m if exact(r) and r["decision"] != "consistent"]
        self.assertEqual(
            (
                len(m),
                len(kept),
                sum(r["prior"] == "Fell short" for r in kept),
                sum(bool(x["review"]) for x in a),
                sum(x["result"] == "Too little data" for x in c),
                sum(int(x["changed"]) for x in a),
                sum(int(x["name_new_pair"]) for x in b),
                sum(int(x["all_new_pair"]) for x in b),
                len(h),
                sum(x["still_linked"] == "0" for x in h),
            ),
            EXPECTED[STUDY],
        )
        self.assertFalse(any(x["result"] == "Passed both checks" for x in c))

    def test_original_identity(self):
        current, archive = cohort()
        m = local("material")
        for r in m:
            self.assertEqual(archive[r["key"]]["inchikey"], r["expected"])
            if r["decision"] == "consistent":
                self.assertEqual(r["calculated"], r["posted"])
            if r["decision"] == "supported by earlier structure":
                self.assertEqual(r["expected"], r["earlier_parent"])
        new = index(local("current"))
        self.assertEqual(current.keys(), new.keys())
        for rec in effects(m):
            k = rec["key"]
            self.assertEqual(rec["current"], new[k]["result"])
            if not rec["review"]:
                self.assertEqual(current[k], new[k])
            else:
                self.assertEqual("material", new[k]["gap"])
                self.assertEqual("Too little data", new[k]["result"])
                self.assertEqual("0", new[k]["growth_for_follow_up"])
                self.assertNotEqual("", rec["set_aside"])
            if rec["changed"]:
                self.assertEqual(
                    (STUDY, rec["name"], rec["old"]),
                    ("copd", "ranitidine", "Fell short"),
                )

    def test_names(self):
        validate()
        self.assertEqual(
            ({"other"}, {"one"}), split("a", {"one", "other"}, {"a": {"one"}})
        )
        self.assertEqual((set(), {"one"}), split("a", {"one"}, {"a": {"one"}}))
        aliases = local("after_names")
        held = [r for r in aliases if r["hold"] == "bicalutamide"]
        self.assertEqual(len(held), 0 if STUDY == "alz" else 40)
        for r in held:
            self.assertEqual(r["name"], "talazoparib")
            self.assertEqual(r["still_linked"], "0")
            self.assertEqual(r["in_outcome_review"], "0")
        self.assertFalse(
            set(index(aliases, "trial", "key"))
            & set(index(read("other_trials/frozen.csv"), "trial", "key"))
        )

    def test_public_tables(self):
        for local_file, public in [
            ("current", "decisions"),
            ("adjustments", "material"),
        ]:
            self.assertEqual(
                (HERE / (local_file + ".csv")).read_bytes(),
                (ROOT.parents[1] / "docs" / (public + ".csv")).read_bytes(),
            )
        held = {v["key"] for v in local("adjustments") if v["review"]}
        for public, origin in [
            ("repeats", "exposure_gaps/quality"),
            ("individual", "individual_wells/review"),
            ("individual-levels", "individual_wells/open_levels"),
            ("partial", "exposure_gaps/partial"),
        ]:
            with (ROOT.parents[1] / "docs" / (public + ".csv")).open(
                encoding="utf8", newline=""
            ) as fp:
                self.assertEqual(
                    [v for v in read(origin + ".csv") if v["key"] not in held],
                    list(csv.DictReader(fp)),
                )


if __name__ == "__main__":
    unittest.main()
