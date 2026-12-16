"""Check identity, conditioning, missing evidence and independent chart joins."""

import unittest
from collections import Counter
from xml.etree import ElementTree as ET

import numpy as np
from rdkit import Chem

import display
import evaluate as ev
from match import BASE, STUDY, TESTS, e, libraries, path, registries, salt_matches
from score_lists import bounds, pairs, summary


def paper(result="Active", **values):
    return dict(PUBCHEM_ACTIVITY_OUTCOME=result, **values)


class TestLibrary(unittest.TestCase):
    def test_form(self):
        acid = Chem.MolToInchiKey(Chem.MolFromSmiles("CC(C)C(=O)O"))
        self.assertTrue(salt_matches(Chem.MolFromSmiles("CC(C)C(=O)[O-].[Na+]"), acid))
        self.assertFalse(salt_matches(Chem.MolFromSmiles("CC(C)C(=O)O.c1ccccc1"), acid))
        self.assertFalse(salt_matches(Chem.MolFromSmiles("CC(C)C(=O)OC.[Na+]"), acid))

    def test_stereo(self):
        parent = Chem.MolToInchiKey(Chem.MolFromSmiles("C[C@@H](N)C(=O)O"))
        self.assertFalse(salt_matches(Chem.MolFromSmiles("C[C@H](N)C(=O)O.Cl"), parent))

    def test_joint(self):
        for a in [ev.YES, ev.NO, ev.OPEN]:
            self.assertEqual(ev.require([a, ev.NO]), ev.NO)
            self.assertEqual(ev.require([a, ev.YES]), a)
        self.assertEqual(ev.combine([]), ev.OPEN)
        self.assertEqual(ev.combine([ev.YES, ev.NO]), ev.OPEN)
        self.assertEqual(ev.combine([ev.YES, ev.OPEN]), ev.OPEN)

    def test_readings(self):
        for p, (n, level) in ev.REQUIRED.items():
            vals = {f"REPLICATE_{i}": str(level) for i in range(n)}
            self.assertEqual(ev.replicated(p, paper(**vals)), ev.YES)
            vals["REPLICATE_0"] = ""
            self.assertEqual(ev.replicated(p, paper(**vals)), ev.OPEN)
            vals["REPLICATE_1"] = str(level - 0.1)
            self.assertEqual(ev.replicated(p, paper(**vals)), ev.NO)

    def test_tau(self):
        good = paper(Phenotype="Inhibitor")
        bad = paper("Inactive", Phenotype="Inactive")
        self.assertEqual(ev.signal("tau", [good, good, bad]), ev.YES)
        self.assertEqual(ev.signal("tau", [good, bad, paper("Inconclusive")]), ev.NO)
        self.assertEqual(ev.signal("tau", [good, good, paper("Inconclusive")]), ev.OPEN)
        self.assertEqual(
            ev.signal("tau", [good, paper(Phenotype="Activator"), bad]), ev.NO
        )

    def test_translation(self):
        a = paper(PS_Inh_2uM="45")
        b = paper("Inactive")
        self.assertEqual(ev.signal("translation", [a, b]), ev.NO)
        a["PS_Inh_2uM"] = "45.01"
        self.assertEqual(ev.signal("translation", [a, b]), ev.YES)
        self.assertEqual(ev.signal("translation", [a, b, paper()]), ev.OPEN)

    def test_singletons(self):
        self.assertEqual(ev.signal("quantity", [paper("Unspecified")]), ev.OPEN)
        self.assertEqual(
            summary(["a", "b", "c"], {"a": 0, "b": 1}),
            {"hits": 1, "misses": 1, "unknown": 1, "upper": 2},
        )
        self.assertEqual(bounds(["a", "b"], ["a", "c"], {"b": 1, "c": 0}), (1, 1))

    def test_holds(self):
        enrolled, _ = registries()
        for r in e.rows(BASE / "materials.csv"):
            if r["status"] in ("exact", "salt"):
                self.assertEqual(r["derived"], r["form_key"])
                self.assertFalse(enrolled[r["key"]]["hold"])
                if r["status"] == "exact":
                    self.assertNotIn(".", r["smiles"])

    def test_lists(self):
        ranks, _, original = e.inputs()
        groups = ev.assays(e.rows(BASE / "materials.csv"))
        for panel, pop, drugs in libraries(e.rows(BASE / "materials.csv")):
            for pairs_ in drugs.values():
                for cid, sid in pairs_:
                    for i in TESTS[panel]:
                        self.assertTrue(
                            any(
                                not sid or row["PUBCHEM_SID"] == sid
                                for row in groups[i, cid]
                            )
                        )
            ids = set(drugs) & set(ranks)
            choices = e.pick(ranks, original, ids)
            self.assertEqual(len(choices), 33)
            if pop == "exact":
                self.assertEqual(
                    ids, {r["id"] for r in e.rows(path(panel) / "outcomes.csv")}
                )

    def test_uncertainty(self):
        group = Counter()
        for r in e.rows(BASE / "all_pairs.csv"):
            self.assertLessEqual(int(r["min_first_extra"]), int(r["max_first_extra"]))
            group[r["panel"], r["rule"], r["pool"], r["cohort"]] += 1
        self.assertEqual(set(group.values()), {528})
        for r in e.rows(BASE / "compared.csv"):
            if r["pool"] == "exact" and r["measured"] == "1" and r["rule"] == "outcome":
                self.assertLessEqual(int(r["max_extra"]), 1)
                self.assertGreaterEqual(int(r["min_extra"]), -1)
                if r["cohort"] == "same test":
                    self.assertEqual((r["min_extra"], r["max_extra"]), ("0", "0"))

    def test_ties(self):
        q = pairs(
            np.array([[1, 1, -1, 0]]), np.array([[1, -1, 0, -1]]), [["a"], list("bcde")]
        )
        self.assertEqual(
            (q["changed"], q["first_only"], q["first_tied"], q["second_tied"]),
            (3, 1, 1, 1),
        )
        self.assertEqual(q["different_medicines"], 4)

    def test_coverage(self):
        rows = e.rows(BASE / "medicines.csv")
        self.assertEqual(len(rows), len(display.MEDS))
        self.assertEqual(len(display.FIRST), display.C["first"])
        self.assertEqual(len(display.KNOWN), display.C["exact"]["answered"])
        self.assertEqual(len(display.SALT), display.C["extra"])
        self.assertLessEqual(display.FIRST, display.KNOWN)
        self.assertFalse(display.KNOWN & display.SALT)
        for k in display.FIRST | display.KNOWN | display.SALT | display.SIGNAL:
            self.assertIn("#other-screens", display.note(k))

    def test_no_new_decisions(self):
        _, current = registries()
        for k, r in display.MEDS.items():
            self.assertEqual(r["gene_decision"], current[k]["result"])

    def test_chart(self):
        ET.fromstring(display.svg())
        rows = display.read("chart.csv")
        if STUDY == "copd":
            self.assertEqual(
                [float(r["level_uM"]) for r in rows], [0.348, 0.933, 3.13, 14.17]
            )
        if STUDY == "osteo":
            self.assertEqual(len({r["sid"] for r in rows}), 1)
            self.assertEqual(
                [float(r["level_uM"]) for r in rows if not r["cell_energy_drop"]], [8]
            )
            self.assertEqual(
                [float(rows[1][f]) for f in ("reporter_drop", "cell_energy_drop")],
                [40.512, 40.386],
            )
            sources = e.index(e.rows(BASE / "files.csv"), ("aid",))
            self.assertEqual(sources["743417"]["sha256"], sources["624132"]["sha256"])
        if STUDY == "alz":
            self.assertEqual([round(float(r["cells_pct"])) for r in rows], [47, 52])
            self.assertTrue(
                all(r["prior_check"] == "fail" and r["level_uM"] == "2" for r in rows)
            )

    def test_ranked(self):
        expected = {
            "airway": (163, 0, 6),
            "quantity": (329, 0, 6),
            "bone": (53, 0, 0),
            "tau": (92, 0, 5),
            "translation": (32, 2, 0),
        }
        for r in e.rows(BASE / "benchmarks.csv"):
            if r["pool"] == "exact" and r["rule"] == "outcome":
                self.assertEqual(
                    tuple(int(r[f]) for f in ("ranked", "passes", "unknown")),
                    expected[r["panel"]],
                )
                self.assertEqual((r["first"], r["repeat"]), ("0", "0"))


if __name__ == "__main__":
    unittest.main()
