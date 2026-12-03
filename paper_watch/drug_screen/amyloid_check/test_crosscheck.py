import pandas as pd

from paper_watch.drug_screen.amyloid_check.crosscheck import structural_conditions


def test_missing_dose_and_culture_stay_unknown():
    data = pd.DataFrame(
        [
            ["a", "double", 50, 80, 80, 80, 80],
            ["a", "triple", 12.5, 34, None, 34, 52],
            ["b", "double", 12.5, 70, -1, 33, 45],
            ["c", "triple", 12.5, 34, None, 34, -1],
        ],
        columns=["chemical", "culture", "dose_uM", "map2", "cux2", "synapses", "b3t"],
    )
    scored = structural_conditions(data)
    assert pd.isna(scored.at["a", "double"])
    assert scored.at["a", "triple"]
    assert not scored.at["b", "double"]
    assert not scored.at["c", "triple"]


def test_missing_required_endpoint_is_unevaluable():
    data = pd.DataFrame(
        [
            ["a", "triple", 12.5, 34, None, None, 52],
            ["b", "triple", 12.5, 34, -1, 34, 52],
            ["c", "double", 12.5, 34, None, 34, 52],
        ],
        columns=["chemical", "culture", "dose_uM", "map2", "cux2", "synapses", "b3t"],
    )
    scored = structural_conditions(data)
    assert pd.isna(scored.at["a", "triple"])
    assert not scored.at["b", "triple"]
    assert pd.isna(scored.at["c", "double"])
    only_double = structural_conditions(data[data.culture == "double"])
    assert pd.isna(only_double.at["c", "triple"])
