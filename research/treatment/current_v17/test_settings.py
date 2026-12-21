"""The release pin can change only explicitly. Never change the archived recipe."""

import json
import unittest
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from active_release import HERE, TRAINED, WHEEL_SHA256, configuration


class Settings(unittest.TestCase):
    def test_pins(self):
        active = configuration()
        self.assertEqual(active["release"], version("particlegan"))
        self.assertEqual(active["wheel_sha256"], WHEEL_SHA256)
        self.assertEqual(active["release"], "0.19.1")
        self.assertEqual(TRAINED, "0.19.0")
        pin = "particlegan==" + active["release"]
        self.assertIn(pin, (HERE.parent / "requirements.txt").read_text().splitlines())
        self.assertIn(
            "-r research/treatment/requirements.txt",
            (HERE.parents[2] / "requirements.txt").read_text().splitlines(),
        )

    def test_edits_fail(self):
        with TemporaryDirectory() as temp:
            d = Path(temp)
            name = "formulation.source.json"
            (d / name).write_bytes((HERE.parent / name).read_bytes())
            archive = "formulation.json"
            (d / archive).write_bytes((HERE.parent / archive).read_bytes())
            for field, value in (
                ("release", TRAINED),
                ("release", "0.16.2"),
                ("wheel_sha256", "0" * 64),
                ("updates", 2000),
                ("recipe", "default"),
                ("draw_jitter", 0.15),
                ("seeds", [22]),
            ):
                active = configuration()
                active[field] = value
                (d / "formulation.active.json").write_text(
                    json.dumps(active, indent=2) + "\n"
                )
                with self.assertRaises(ValueError):
                    configuration(d)
            (d / "formulation.active.json").write_bytes(
                (HERE.parent / "formulation.active.json").read_bytes()
            )
            self.assertEqual(configuration(d), configuration())
            (d / name).write_bytes((d / "formulation.active.json").read_bytes())
            with self.assertRaises(ValueError):
                configuration(d)
