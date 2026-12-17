"""Give each unordered pair one row across two different comparisons."""

import argparse

import numpy as np
import pandas as pd

from cohort import STUDY, local, save
from judge import verify


def produce(check):
    t, p = verify()
    a = t.join(local("outcomes.csv.gz"))
    sel = local("selected.csv")
    names = local("coverage.csv").set_index("key").name
    clear = set(sel[sel.scope.eq("Primary")].row)
    extra = set(sel[sel.scope.eq("New")].row)
    observed = {}
    for label in ("Exact", "Primary"):
        for r in a[a.set.eq(label) & a.swap.eq(0)].itertuples():
            k = r.left, r.right
            row = observed.setdefault(
                k,
                {
                    "left_name": names[r.left],
                    "left_id": r.left,
                    "right_name": names[r.right],
                    "right_id": r.right,
                },
            )
            row[label + "_left_uM"] = r.d1
            row[label + "_right_uM"] = r.d2
            row[label + "_variant"] = r.cell
            row[label + "_first_left"] = r.first_left
            row[label + "_first_right"] = r.first_right
            row[label + "_repeat_left"] = r.second_left
            row[label + "_repeat_right"] = r.second_right
            row[label + "_order_credit"] = 0.5 + 0.5 * np.sign(
                p.loc[r.Index, "Raw"]
            ) * np.sign(r.actual)
            if label == "Primary":
                row["left_fraction"] = r.f1
                row["right_fraction"] = r.f2
                row["new"] = r.new
                row["largest_quarter"] = r.Index in clear
                row["largest_new_quarter"] = r.Index in extra
    out = pd.DataFrame(observed.values()).sort_values(["left_name", "right_name"])
    out["match"] = np.select(
        [out.Exact_left_uM.isna(), out.Primary_left_uM.isna()],
        ["New", "Exact concentration only"],
        "Both",
    )
    if not out.new.eq(True).equals(out.match.eq("New")):
        raise ValueError("Incorrect overlap")
    save("lookup.csv", out, check)
    print(STUDY, len(out), out.match.value_counts().to_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    produce(p.parse_args().check)
