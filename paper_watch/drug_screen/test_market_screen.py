"""Protect splits and eligibility in the prospective marketed-drug ranking."""

import pandas as pd
from market_registry import eligible_products
from market_screen import (
    describe_marketed,
    novelty_group,
    retrospective,
    structure_keys,
)
from rdkit import Chem


def test_market_eligibility_uses_product_status_route_and_ingredients():
    product = {
        "active_ingredients": [{"name": "EXAMPLE"}],
        "route": "ORAL",
        "marketing_status": "HUMAN PRESCRIPTION DRUG",
        "application_type": "N",
        "application_number": "001234",
        "brand_name": "Example",
    }
    products = [
        product,
        {**product, "marketing_status": "DISCONTINUED"},
        {**product, "route": "TOPICAL"},
        {**product, "active_ingredients": [{"name": "X"}, {"name": "Y"}]},
    ]
    assert eligible_products([{"product_number": "001", "products": products}]) == {
        "EXAMPLE": [("N", "001234", "001", "Example")]
    }


def test_salts_ambiguous_names_and_family_boundaries():
    ingredients = pd.DataFrame(
        [("A", 1, "CCN"), ("A SALT", 1, "CC[NH3+].[Cl-]"), ("B", 2, "")],
        columns=["name", "n_compounds", "smiles"],
    )
    groups, audit = describe_marketed(ingredients)
    assert groups == {"CCN": ["A", "A SALT"]}
    assert audit.status.tolist()[-1] == "missing or ambiguous identity"
    original = structure_keys(Chem.MolFromSmiles("C[C@H](O)c1ccccc1"))
    known = [{key} for key in original]
    stereo = structure_keys(Chem.MolFromSmiles("C[C@@H](O)c1ccccc1"))
    assert novelty_group(False, stereo, known, 1) == "training connectivity"
    same_scaffold = structure_keys(Chem.MolFromSmiles("Fc1ccccc1"))
    assert novelty_group(False, same_scaffold, known, 0.1) == "unseen analog"
    distinct = structure_keys(Chem.MolFromSmiles("CCN"))
    assert novelty_group(False, distinct, known, 0.65) == "unseen analog"
    assert (
        novelty_group(False, distinct, known, 0.649) == "unseen, no direct family link"
    )


def test_retro_uses_only_exact_marketed_parents_and_preserves_missing_confirmation():
    panel = pd.DataFrame(
        {
            "fold": [0, 0, 1, 1],
            "hit": [True, True, False, True],
            "network": [20, 1, 2, 1],
            "neighbor": [20, 1, 1, 2],
            "ridge": [20, 1, 1, 2],
            "worst_tau": [-3, -3, 0, -3],
            "worst_viability": [0, 0, -2, 0],
        },
        index=["a", "b", "c", "d"],
    )
    confirmations = pd.DataFrame({"confirmation_repeat_positive": [False]}, index=["d"])
    picks, hits, summary = retrospective(
        panel, {"b": "B", "c": "C", "d": "D"}, confirmations
    )
    assert set(picks.parent) == {"b", "c", "d"}
    assert summary["successful_picks"] == {"network": 1, "neighbor": 2, "ridge": 2}
    assert summary["expected_random_hits"] == 1.5
    assert pd.isna(hits.loc["b", "confirmation_repeat_positive"])
    assert not hits.loc["d", "confirmation_repeat_positive"]
