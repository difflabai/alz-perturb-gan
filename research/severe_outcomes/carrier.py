"""Transport severity within APOE ε4 groups and evaluate against held-out symptoms."""

import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent
INDEX = ["arm", "group"]


def read_inputs(group_file, totals_file):
    groups = pd.read_csv(ROOT / group_file).set_index(INDEX, verify_integrity=True)
    expected = pd.MultiIndex.from_product(
        [["active", "control"], ["carrier", "noncarrier"]], names=INDEX
    )
    if not groups.sort_index().index.equals(expected):
        raise ValueError(f"Incomplete APOE groups in {group_file}")
    totals = pd.read_csv(ROOT / totals_file).set_index("arm").sort_index()
    pd.testing.assert_frame_equal(groups.groupby("arm").sum(), totals)
    return groups


def update():
    source = read_inputs("carrier_source.csv", "source.csv")
    target = read_inputs("carrier_broader.csv", "target_broader.csv")
    arm = source.groupby("arm").transform("sum")
    within = (source.specific_event + 0.5) / (source.any_event + 1)
    fallback = (arm.specific_event + 0.5) / (arm.any_event + 1)
    target["source_fraction"] = within.where(source.any_event > 0, fallback)
    target["expected_cases"] = target.any_event * target.source_fraction
    target["predicted_risk"] = target.expected_cases / target.participants
    target.to_csv(ROOT / "carrier_updated.csv", float_format="%.15g")


def score():
    target = pd.read_csv(ROOT / "carrier_updated.csv").set_index(INDEX)
    observed = read_inputs("carrier_specific.csv", "target_specific.csv")
    target = target.join(observed)
    arms = target.groupby("arm")[
        ["participants", "any_event", "specific_event", "expected_cases"]
    ].sum()
    arms["group"] = "all"
    rows = pd.concat([target.reset_index(), arms.reset_index()], ignore_index=True)
    rows["predicted_risk"] = rows.expected_cases / rows.participants
    rows["observed_risk"] = rows.specific_event / rows.participants
    cis = [
        binomtest(s, n).proportion_ci(method="wilson")
        for s, n in zip(rows.specific_event, rows.participants)
    ]
    rows["lower95"], rows["upper95"] = zip(*cis)
    rows.to_csv(ROOT / "carrier_scores.csv", index=False, float_format="%.15g")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["update", "score"])
    {"update": update, "score": score}[cli.parse_args().step]()
