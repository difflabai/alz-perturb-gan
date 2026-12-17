"""Plain-language download. Background estimates never fill missing outcome cells."""

import argparse

from recheck import local, r, write


def run(check):
    rows = []
    for x in sorted(local("gaps.csv"), key=lambda e: e["name"]):
        actual = int(x["wells_pairs"])
        repeated = int(x["wells_repeated"])
        condition = (
            "Earlier upper estimate"
            if x["earlier_max_uM"]
            else "Full lab range only. No upper estimate"
        )
        reason = (
            "No two usable levels"
            if actual == 0
            else "Gene target missed or growth warning"
            if r.WARN in x["wells_direct"]
            else "Gene target missed"
        )
        if x["wells_direct_passes"] not in ("No estimate", "None"):
            raise ValueError("New result")
        rows.append(
            {
                "Medicine": x["name"],
                "Original decision": r.GAP,
                "What we allowed": condition,
                "Upper estimate in blood (micromolar)": x["earlier_max_uM"],
                "First lab level (micromolar)": x["lowest"],
                "Possible pairs in individual wells": actual,
                "Pairs with two plates at both levels": repeated,
                "Result over possible pairs": reason,
                "Fewest extra plate readings for coverage": x["floor_readings"],
                "Chosen by only one side in a recent list comparison": "yes"
                if x["comparison"]
                else "no",
                "ID": x["key"],
            }
        )
    write("medicines.csv", rows, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
