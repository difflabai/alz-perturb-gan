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
