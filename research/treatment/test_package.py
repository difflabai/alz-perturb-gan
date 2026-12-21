"""Exercise installation pins and the real synthetic CPU training entry point."""

import json
import tomllib
import unittest
from importlib.metadata import version
from pathlib import Path

import torch
from alz_perturb_gan.data import make_synthetic
from alz_perturb_gan.gan import RECIPE, RELEASE, train_gan_decision

TREATMENT = Path(__file__).resolve().parent
ROOT = TREATMENT.parents[1]


class CurrentPackage(unittest.TestCase):
    def test_versions(self):
        self.assertEqual(version("particlegan"), "0.19.1")
        self.assertEqual(RELEASE, version("particlegan"))
        pin = f"particlegan=={RELEASE}"
        package = tomllib.loads((ROOT / "pyproject.toml").read_text())
        self.assertIn(pin, package["project"]["dependencies"])
        self.assertIn(pin, (TREATMENT / "requirements.txt").read_text().splitlines())

    def test_cpu_step_and_prediction(self):
        torch.set_num_threads(1)
        data = make_synthetic(seed=22, cells_per=3)
        obj = train_gan_decision(data, steps=3, seed=22)
        cfg = json.loads((TREATMENT / "formulation.active.json").read_text())
        self.assertEqual(RECIPE, "unified_v17")
        self.assertEqual(cfg["release"], RELEASE)
        self.assertEqual(RECIPE, cfg["recipe"])
        for key, value in {**cfg["settings"], **cfg["variants"]["primary"]}.items():
            if key == "prior_sigma":
                self.assertAlmostEqual(obj.prior.manipulators[0].sigma, value)
            elif key == "batch_size":
                self.assertEqual(
                    obj.recipe.batch_size, min(value, len(data.cell_control))
                )
            else:
                self.assertAlmostEqual(getattr(obj.recipe, key), value)
        self.assertEqual(obj.steps_completed, 3)
        for series in obj.history.values():
            self.assertEqual(len(series), 3)
            self.assertTrue(torch.isfinite(torch.tensor(series)).all())
        names = [x.name for x in data.named("eval")]
        predictions = obj.predict_profiles(data, names, n_draws=2)
        self.assertEqual(tuple(predictions.shape), (len(names), data.n_genes))
        self.assertTrue(torch.isfinite(predictions).all())


if __name__ == "__main__":
    unittest.main()
