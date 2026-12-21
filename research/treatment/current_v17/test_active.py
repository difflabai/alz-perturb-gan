"""Exercise release validation, source provenance and training receipts."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import active_receipts as receipts
import active_release as active
import active_train as training


class Settings(unittest.TestCase):
    def test_published(self):
        wheel = {
            "packagetype": "bdist_wheel",
            "yanked": False,
            "digests": {"sha256": active.WHEEL_SHA256},
        }
        record = {"info": {"version": active.RELEASE}, "urls": [wheel]}
        self.assertEqual(active.published(record), active.RELEASE)
        for edit in [
            {"yanked": True},
            {"digests": {"sha256": active.TRAINED_WHEEL}},
            {"packagetype": "sdist"},
        ]:
            with self.assertRaises(ValueError):
                active.published(dict(record, urls=[dict(wheel, **edit)]))
        with self.assertRaises(ValueError):
            active.published(dict(record, urls=[wheel, wheel]))
        with self.assertRaises(ValueError):
            active.published(dict(record, info={"version": "1.0"}))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "fake.whl"
            p.write_bytes(b"unverified")
            with self.assertRaises(ValueError):
                active.audit(p)
        with (
            patch.object(active.metadata, "version", return_value=active.TRAINED),
            self.assertRaises(RuntimeError),
        ):
            active.configuration()

    def test_training_identity(self):
        with self.assertRaises(ValueError):
            training.private(training.HERE / "fits")
        model = {"one": np.array([1.0, 0.0], np.float32)}
        stored = dict(model, release=np.array(active.TRAINED))
        self.assertEqual(training.compare(model, stored), 1)
        for edit in [
            {},
            {"one": np.array([1.0, -0.0], np.float32)},
            {"one": np.array([1.0, 0.0])},
            {"one": model["one"][:, None]},
        ]:
            with self.assertRaises(ValueError):
                training.compare(edit, stored)

    def test_duplicate_log(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "fit.log"
            line = '{"arm":"v21-mixed","checkpoint":"example"}\n'
            p.write_text("training\n" + line)
            self.assertEqual(list(receipts.reports(p)), ["example"])
            p.write_text(line * 2)
            with self.assertRaises(ValueError):
                receipts.reports(p)

    def test_inconsistent_training_results(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "empty.log"
            p.write_text("missing\n")
            with self.assertRaises(ValueError):
                receipts.run(False, None)
            with self.assertRaises(ValueError):
                receipts.run(True, (p, p))


if __name__ == "__main__":
    unittest.main()
