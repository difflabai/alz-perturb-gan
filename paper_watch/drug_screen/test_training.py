"""Regression checks for boundaries that would otherwise inflate the chemistry benchmark."""

import numpy as np
import torch
from predict import predict
from structures import parent_structure, registry_number, structure_groups
from train import fit_ensemble, margin


def test_chemical_identity_boundaries():
    assert registry_number(965526) == "965-52-6"
    assert registry_number("965-52-7") == ""
    assert parent_structure("C[NH3+].[Cl-]") == parent_structure("CN")
    assert parent_structure("CCN.CCCCCCOCCCCCC") == ""
    mols = [
        "CCOc1ccccc1",
        "CCc1ccccc1",
        "C[C@@H](O)CO",
        "C[C@H](O)CO",
        "COCOCOCOCOCO",
        "c1ccncc1",
        "C1CCCCC1",
    ]
    _, sim, group, fold = structure_groups(mols)
    assert fold[0] == fold[1] and group[2] == group[3]
    assert np.all(sim[fold[:, None] != fold[None, :]] < 0.65)
    assert len(np.unique(group)) >= 4


def test_checkpoint_matches_in_memory_predictions(tmp_path):
    torch.set_num_threads(1)
    mols = ["CCO", "CCN", "c1ccccc1", "C1CCCCC1", "CCC(=O)O"]
    x, _, _, _ = structure_groups(mols)
    y = np.arange(20).reshape(5, 4) / 5 - 2
    file = tmp_path / "fit.npz"
    expected = fit_ensemble(x, y, x, file)
    np.testing.assert_allclose(predict(file, mols), expected, atol=1e-6)
    assert margin(np.array([[0, 0, -3, 1], [0, 0, -3, -2]])).tolist() == [1, -1]
