"""Regression checks for the ParticleGAN release comparison."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from refit_check import STEPS, VERSION, compare, records


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.old = self.root / "old.npz"
        self.fresh = self.root / "fresh.npz"
        self.base = {
            **{f"support_{i}": np.array([[1, 2]], dtype="f4") for i in STEPS},
            "training_sha256": np.array("abc"),
            "weights": np.array([1.0, -0.0]),
        }
        np.savez(self.old, **self.base, release="0.18.0")

    def check(self, **kw):
        np.savez(self.fresh, **{**self.base, "release": VERSION, **kw})
        return compare(self.old, self.fresh, self.root)

    def test_only_release_should_change(self):
        row = self.check()
        self.assertEqual(row["fields_checked"], len(self.base))
        self.assertEqual(row["changed_fields"], "")
        self.assertNotEqual(row["sha256"], row["retrained_sha256"])
        for step in STEPS:
            self.assertEqual(row[f"max_diff_{step}"], 0)

    def test_every_byte_shape_and_dtype_matter(self):
        for changed in (
            np.array([1.0, 0.0]),
            np.array([[1.0, -0.0]]),
            np.array([1, 0], dtype="i8"),
        ):
            self.assertEqual(self.check(weights=changed)["changed_fields"], "weights")
        row = self.check(training_sha256="xyz", support_3000=np.array([[1, 3]], "f4"))
        self.assertEqual(row["max_diff_3000"], 1)
        self.assertEqual(row["changed_fields"], "support_3000|training_sha256")

    def test_release_fields_and_finite_output(self):
        for wrong in (
            {"release": "0.18.0"},
            {"unknown": 1},
            {"support_3000": np.array([[np.nan, 1]])},
        ):
            with self.assertRaises(ValueError):
                self.check(**wrong)

    def test_nested_group_and_lung_controls(self):
        for name in ["current_v17", "human_targets/cells"]:
            for sub in ("independent", "fit"):
                p = self.root / name / sub
                p.mkdir(parents=True)
                (p / "fold0-22.npz").touch()
        (self.root / "weights").mkdir()
        (self.root / "weights" / "fold0-primary-22.npz").touch()
        found = list(records(self.root))
        self.assertEqual(len(found), 5)
        self.assertEqual(sum(r[1] == "weights" for r in found), 1)
        self.assertEqual(sum(str(r[0]) == "human_targets/cells" for r in found), 2)


if __name__ == "__main__":
    unittest.main()
