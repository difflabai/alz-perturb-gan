"""Guard compound pairing, the independent toxicity gate and the locked model intersection."""

import pandas as pd
from amyloid_screen import PRIMARY_GROUP, join_retests, parents_table, transfer


def test_retest_ids_cannot_turn_a_component_into_confirmation_of_a_mixture():
    columns = ["source_row", "screen_name", "library_id", "ab42", "ratio", "survival"]
    first = pd.DataFrame(
        [
            [2, "SINGLE", "0007", 0.8, 1.0, 0.90],
            [3, "MIXTURE", "2", 0.7, 0.99, 0.99],
            [4, "DEPLETED", "3", 0.4, 0.90, 0.7],
            [5, "OTHER SAMPLE", "4", 0.9, 0.85, 0.99],
        ],
        columns=columns,
    )
    second = pd.DataFrame(
        [
            [2, "SINGLE", "7", 0.95, 0.90, 1.0],
            [3, "COMPONENT A", "2", 0.50, 0.60, 0.9],
            [4, "COMPONENT B", "2", 0.50, 0.60, 0.9],
            [5, "WRONG", "3", 0.40, 0.50, 0.80],
        ],
        columns=["source_row", "screen_name", "library_id", "ab40", "ab42", "ratio"],
    )
    ids = pd.Series(
        {"SINGLE": "C1", "OTHER SAMPLE": "C1", "MIXTURE": "C2", "DEPLETED": "C3"}
    )
    joined = join_retests(first, second, ids).set_index("screen_name", drop=False)
    assert joined.loc["SINGLE", "retest_pass"]
    assert pd.isna(joined.loc["DEPLETED", "retest_pass"])
    assert pd.isna(joined.loc["MIXTURE", "retest_pass"])
    assert not joined.loc["DEPLETED", "primary_pass"]
    table = parents_table(joined)
    assert table.loc["C1", "retest_status"] == "pass"
    assert not table.loc["C1", "repeated"]


def test_frozen_top_five_cannot_be_replaced_by_ranked_drugs_that_have_outcomes():
    predictions = pd.DataFrame(
        {
            "ingredient": ["a", "b", "c", "d", "e", "f"],
            "group": [PRIMARY_GROUP] * 6,
            "within_group_rank": range(1, 7),
            "network_margin": [5, 4, 3, 2, 1, 0],
        },
        index=list("abcdef"),
    )
    observed = pd.DataFrame(
        {
            "ab42": [0.8, 0.6],
            "ratio": [0.8, 0.9],
            "survival": [0.9, 0.9],
            "primary_pass": [True, True],
        },
        index=["b", "f"],
    )
    both, original, summary = transfer(observed, predictions)
    assert list(both.index) == ["b", "f"]
    assert list(original.index) == list("abcde")
    assert summary["original_five_measured"] == 1
    assert summary["top_n"]["5"]["n"] == 2


def test_exact_lookup_preserves_a_formulation_slash(monkeypatch, tmp_path):
    from market_registry import resolver

    def get(url, *, params, timeout):
        assert url.endswith("/name/property/SMILES/JSON")
        assert params == {"name": "X W/V IN VEHICLE"}

        class Response:
            status_code = 200

            def raise_for_status(self):
                pass

            def json(self):
                return {"PropertyTable": {"Properties": [{"CID": 1, "SMILES": "CC"}]}}

        return Response()

    monkeypatch.setattr("market_registry.requests.get", get)
    resolve = resolver(tmp_path)
    assert resolve("X W/V IN VEHICLE")["cid"] == 1
