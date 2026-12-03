"""Checks for survival-dependent labeling and training-blind shortlist comparisons."""

import numpy as np
import pandas as pd
import pytest
from train_model import fit_predict, panel_from


def test_conservative_parent_label_and_unknown_identity(tmp_path):
    source = pd.DataFrame(
        {
            "screen_name": ["A", "A salt", "B", "unknown", "vehicle"],
            "source_row": range(2, 7),
            "vehicle": [False, False, False, False, True],
            "ab42": [0.75, 0.79, 0.80, 0.6, 1.0],
            "ratio": [0.90, 0.95, 1.0, 0.7, 1.0],
            "survival": [0.92, 0.88, 0.90, 0.8, 1.0],
        }
    )
    ids = pd.DataFrame(
        {
            "name": ["A", "A salt", "B", "unknown"],
            "n_compounds": [1, 1, 1, 0],
            "smiles": ["CCN", "CCN.Cl", "C1CC1", ""],
            "cid": [1, 2, 3, ""],
        }
    )
    src = tmp_path / "primary.csv"
    reg = tmp_path / "identities.csv"
    source.to_csv(src, index=False)
    ids.to_csv(reg, index=False)
    rows, cov, screened, names = panel_from(src, reg)
    parent = rows.set_index("parent")
    assert parent.loc["CCN", "amyloid_only"] and not parent.loc["CCN", "joint"]
    assert parent.loc["CCN", "n_source_rows"] == 2
    assert parent.loc["C1CC1", "joint"]
    assert cov["unmapped_rows"] == 1 and cov["vehicle_rows"] == 1
    assert screened == {"CCN", "C1CC1"} and "unknown" in names


@pytest.mark.parametrize("model", ["ridge", "neighbor"])
def test_survival_blind_head_independent_of_joint_and_survival_labels(model):
    rng = np.random.default_rng(31415)
    x = rng.integers(0, 2, size=(20, 12)).astype(float)
    y = rng.normal(size=(20, 5))
    comparisons = rng.random((4, 20))
    predicted = fit_predict(model, x, y, x[:4], comparisons)
    other = y.copy()
    other[:, [0, 4]] += 1
    changed = fit_predict(model, x, other, x[:4], comparisons)
    np.testing.assert_allclose(changed[:, 1], predicted[:, 1])
    np.testing.assert_allclose(changed[:, 0], predicted[:, 0] + 1)


def test_market_excludes_assay_parent_and_unresolved_matching_name(
    tmp_path, monkeypatch
):
    import train_model as module

    (tmp_path / "market").mkdir()
    (tmp_path / "results").mkdir()
    pd.DataFrame(
        [("In assay", "CCN"), ("Unmapped in assay", "CCCO"), ("New", "C1CC1")],
        columns=["name", "smiles"],
    ).assign(n_compounds=1).to_csv(tmp_path / "market/ingredients.csv", index=False)
    pd.DataFrame({"parent": ["C1CC1"]}).to_csv(
        tmp_path / "results/held_out_predictions.csv", index=False
    )
    monkeypatch.setattr(module, "DRUG_SCREEN", tmp_path)
    panel = pd.DataFrame({"parent": ["CCN", "CO"]})
    x, *_ = module.structure_groups(panel.parent.tolist())
    y = np.array([[0, 1, 0.75, 0.90, 0.89], [1, 1, 0.78, 0.87, 0.95]])
    summary = module.eligible_market(
        "neighbor", panel, x, y, {"CCN", "CO"}, {"UNMAPPED IN ASSAY"}, tmp_path
    )
    result = pd.read_csv(tmp_path / "marketed_predictions.csv")
    assert summary["eligible"] == 1 and summary["top_ten"] == ["New"]
    assert list(result.ingredient) == ["New"] and result.in_tau_training.all()


def test_known_prochlorperazine_salt_stays_out_of_fresh_queue():
    from corrected_identities import salt_parent
    from train_model import DRUG_SCREEN, HERE

    ids = pd.read_csv(DRUG_SCREEN / "amyloid/identities.csv").set_index("name")
    name = "PROCHLORPERAZINE EDISYLATE"
    parent, counterion = salt_parent(name, ids.loc[name, "smiles"])
    audit = pd.read_csv(HERE / "market_identity_audit.csv")
    prior = audit[audit.ingredient == "PROCHLORPERAZINE MALEATE"].iloc[0]
    assert parent == prior.parent and counterion and not prior.retained
    assert name in prior.prior_screen_names
    fresh = pd.read_csv(HERE / "identity_checked_market.csv")
    assert prior.parent not in set(fresh.parent)


def test_registry_product_filters_preserve_ranked_scores():
    from train_model import HERE

    reviewed = pd.read_csv(HERE / "identity_checked_market.csv")
    original = pd.read_csv(HERE / "marketed_predictions.csv").set_index("rank")
    flags = pd.read_csv(HERE / "registry_nonchemicals.csv")
    assert set(flags.loc[flags.panel == "market", "original_rank"]).isdisjoint(
        reviewed.original_rank
    )
    assert "BENZALKONIUM CHLORIDE" in set(flags.loc[flags.panel == "assay", "name"])
    np.testing.assert_allclose(
        reviewed.predicted_joint,
        original.loc[reviewed.original_rank, "predicted_joint"],
        rtol=0,
        atol=1e-15,
    )
