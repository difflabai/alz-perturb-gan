"""Regression checks for dropped fit groups and inconsistent serialized state."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from verify_formulation import RESEARCH, check_state, checkpoint_inventory


class FormulationAuditTest(unittest.TestCase):
    def test_detects_dropped_pairs_and_entire_groups(self):
        spec = {"variants": {"primary": {}, "challenger": {}}, "seeds": [22, 251]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "fit_groups.txt").write_text("study/fits/a\nstudy/fits/b\n")
            for group in ("a", "b"):
                dest = root / "study/fits" / group
                dest.mkdir(parents=True)
                for variant in spec["variants"]:
                    for seed in spec["seeds"]:
                        for suffix in ("pt", "json"):
                            (dest / f"{variant}-{seed}.{suffix}").touch()
            self.assertEqual(len(checkpoint_inventory(root, spec)), 8)
            for file in sorted(dest.iterdir()):
                file.unlink()
                with self.assertRaisesRegex(ValueError, "registered fit groups"):
                    checkpoint_inventory(root, spec)

    def test_detects_incompatible_network_and_prior(self):
        spec = json.loads((RESEARCH / "patient_outcomes/formulation.json").read_text())
        source = RESEARCH / "patient_outcomes/fits/primary-22.pt"
        with tempfile.TemporaryDirectory() as directory:
            weight = Path(directory) / source.name
            state = torch.load(source, weights_only=True, map_location="cpu")
            state["prior"]["manipulators.0._extra_state"]["config"]["sigma"] = spec[
                "draw_jitter"
            ]
            torch.save(state, weight)
            with self.assertRaisesRegex(ValueError, "training prior"):
                check_state(weight, spec)
            state["prior"]["manipulators.0._extra_state"]["config"]["sigma"] = spec[
                "variants"
            ]["primary"]["prior_sigma"]
            state["critic"]["net.2.weight"] = state["critic"]["net.2.weight"][:-1]
            torch.save(state, weight)
            with self.assertRaisesRegex(ValueError, "ALZ architecture"):
                check_state(weight, spec)


if __name__ == "__main__":
    unittest.main()
