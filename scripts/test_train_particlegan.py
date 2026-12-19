"""Smoke tests for training dispatch, replay guards and private intermediate data."""

import argparse
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import train_particlegan as entry


class TrainingTest(unittest.TestCase):
    def setUp(self):
        cli = argparse.ArgumentParser()
        entry.add_options(cli)
        self.parse = cli.parse_args
        self.data = tempfile.TemporaryDirectory()
        self.addCleanup(self.data.cleanup)

    def execute(self, *args, stop=False):
        files = []

        def record(*command, **_options):
            files.append(command)
            if stop and "--cache" in command:
                raise RuntimeError("Simulated changed weights")

        out = io.StringIO()
        with (
            patch.object(entry, "invoke", side_effect=record),
            patch.object(entry, "version", return_value=entry.RELEASE),
            contextlib.redirect_stdout(out),
        ):
            if stop:
                with self.assertRaisesRegex(RuntimeError, "changed weights"):
                    entry.run(self.parse(["--source", self.data.name, *args]))
            else:
                entry.run(self.parse(["--source", self.data.name, *args]))
        return files, out.getvalue()

    def test_current_training_and_alz_recipe(self):
        for extra, arm in [
            ([], "v21-mixed"),
            (["--recipe", "unified_v17", "--workers", "1"], "v17-mixed"),
        ]:
            files, summary = self.execute(*extra)
            self.assertEqual(files[0], ("label_lock.py", "--lock", "--check"))
            self.assertEqual(
                files[1][:3],
                ("refit_inputs.py", "current_v17", Path(self.data.name).resolve()),
            )
            cache = files[1][-1]
            self.assertCountEqual(
                files[2:-1],
                [
                    (
                        "label_lock.py",
                        "--cache",
                        cache,
                        "--arm",
                        arm,
                        "--seed",
                        s,
                        "--check",
                    )
                    for s in ("22", "251")
                ],
            )
            self.assertEqual(
                files[-1],
                ("label_score.py", cache, Path(self.data.name).resolve(), "--check"),
            )
            self.assertFalse(Path(cache).exists())
            self.assertIn("held_out", summary)

    def test_verify_without_donors(self):
        with (
            patch.object(entry, "invoke") as launch,
            patch.object(entry, "version", return_value=entry.RELEASE),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            entry.run(
                self.parse(["--verify-only", "--source", self.data.name + "/missing"])
            )
            launch.assert_called_once_with("label_lock.py", "--lock", "--check")

    def test_reject_bad_run(self):
        with (
            patch.object(entry, "version", return_value="0.18.1"),
            patch.object(entry, "invoke") as launch,
        ):
            with self.assertRaisesRegex(
                RuntimeError, entry.RELEASE.replace(".", "[.]")
            ):
                entry.run(self.parse([]))
            with self.assertRaisesRegex(ValueError, "positive"):
                entry.run(self.parse(["--workers", "0"]))
            launch.assert_not_called()

    def test_failure_cleans_up_and_aborts_before_scoring(self):
        files, out = self.execute(stop=True)
        self.assertNotIn("label_score.py", [r[0] for r in files])
        self.assertNotIn("Matched all", out)
        self.assertFalse(Path(files[1][-1]).exists())

    def test_child_runtime(self):
        with (
            patch.dict(
                os.environ,
                {
                    "OMP_NUM_THREADS": "22",
                    "MKL_CBWR": "COMPATIBLE",
                    "PYTHONOPTIMIZE": "2",
                },
            ),
            patch.object(subprocess, "run") as command,
        ):
            entry.invoke("label_lock.py", "--lock", "--check")
            args, kw = command.call_args
            self.assertEqual(
                args[0], [sys.executable, "-B", "label_lock.py", "--lock", "--check"]
            )
            self.assertEqual(kw["cwd"], entry.STUDY)
            self.assertEqual(kw["env"]["OMP_NUM_THREADS"], "1")
            self.assertNotIn("MKL_CBWR", kw["env"])
            self.assertNotIn("PYTHONOPTIMIZE", kw["env"])
            self.assertTrue(kw["check"])
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "22")


if __name__ == "__main__":
    unittest.main()
