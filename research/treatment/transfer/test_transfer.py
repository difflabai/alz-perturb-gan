import unittest

import numpy as np
from tokenizers import Tokenizer

from chemical import DRUG_SCREEN, roberta, tokenize, trained
from cohort import all_trials, cache
from forward import audit
from transfer import blend, cosine_to, held, tanimoto


class Transfer(unittest.TestCase):
    def test_atom_map(self):
        _, v, _ = roberta()
        a = "C[C@@H](Cl)CBr"
        self.assertEqual(tokenize(a, v), [12, 16, 35, 17, 28, 18, 16, 37, 13])
        self.assertNotEqual(
            tokenize(a, v),
            Tokenizer.from_file(str(cache() / "model/tokenizer.json")).encode(a).ids,
        )
        self.assertIn(v["[UNK]"], tokenize("[NotARealAtom]", v))

    def test_no_overlap(self):
        z = all_trials()
        self.assertEqual(z.anchor.sum(), 6)
        self.assertEqual(z.inchikey.str[:14].nunique(), 37)
        for s in ("copd", "osteo", "alz"):
            self.assertEqual(held(s).anchor.sum(), 2)

    def test_same_anchor(self):
        # First item wins for two networks on opposite anchors.
        base = {
            "chemberta": np.array([[2, 1], [1, 2]]),
            "assay": np.array([[1, 2], [2, 1]]),
            "cg_separate": np.array([[3, 1], [3, 4]]),
        }
        x = blend(base)
        np.testing.assert_allclose(x["chem_only"], 0.75)
        np.testing.assert_allclose(x["fusion"], [[0.75, 2 / 3], [0.75, 5 / 6]])

    def test_similarity(self):
        x = np.array([[1, 0], [0, 1], [1, 1]])
        np.testing.assert_array_equal(tanimoto(x, [0, 1]), [[1, 0], [0, 1], [0.5, 0.5]])
        np.testing.assert_allclose(cosine_to(x, [0, 1])[2], 2**-0.5)
        with self.assertRaises(ValueError):
            cosine_to(np.zeros((3, 5)), [0, 1])

    def test_saved_heads(self):
        import sys

        sys.path.insert(0, str(DRUG_SCREEN))
        from predict import predict
        from rdkit import Chem
        from structures import FINGERPRINT, parent_structure

        smiles = list(all_trials().smiles)
        fp = np.stack(
            [
                FINGERPRINT.GetFingerprintAsNumPy(
                    Chem.MolFromSmiles(parent_structure(s))
                )
                for s in smiles
            ]
        )
        hidden, y = trained(fp)
        self.assertEqual(hidden.shape, (3, 37, 16))
        expected = predict(DRUG_SCREEN / "results/network.npz", smiles)
        np.testing.assert_allclose(y, expected, atol=1e-7)

    def test_bad_width(self):
        with self.assertRaises(ValueError):
            audit([], np.zeros((0, 2, 3), np.uint16))
