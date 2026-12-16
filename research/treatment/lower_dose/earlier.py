"""Compare screens on the exact same medicine, level, cell line and time."""

import argparse

import numpy as np
import pandas as pd

from score import error, rho
from source_panel import CUT, HERE, STUDY, e, emit, read


def run(check):
    a = read("cases.csv").query("known==1")
    old = read("../levels/evaluation.csv.gz").query("role=='listed'")
    rules = list(old.columns[6 : old.columns.get_loc("score")])
    if not old[["key", "level"]].duplicated().sum() == 0:
        raise ValueError("multiple drug results")
    x = a.merge(
        old,
        how="left",
        left_on=["key", "low_uM"],
        right_on=["key", "level"],
        validate="1:1",
        suffixes=("", "_old"),
    )
    if len(x) != len(a):
        raise ValueError("sample loss")
    t = x[x.level.notna()].copy()
    if t.score.isna().any() or not t.name.eq(t.name_old).all():
        raise ValueError("registration")
    cut = read("../individual_wells/cutoffs.csv").set_index("view").cutoff["score"]
    for i in ["l_all", "score", "h_all", "Copy 10 µM"]:
        if not np.isfinite(t[i]).all():
            raise ValueError("missing score")
    t["old_high"] = t["Copy 10 µM"]
    t["old_low"] = t["score"]
    t["old_cut"] = cut
    t["plate_cut"] = CUT
    t["old_over"] = t["score"].gt(cut)
    t["plate_over"] = t.l_all.gt(CUT)
    aux = read("../individual_wells/levels.csv.gz")[
        ["key", "pert_dose", "combined_direct", "score", "direct"]
    ]
    t = t.merge(
        aux,
        left_on=["key", "level"],
        right_on=["key", "pert_dose"],
        validate="1:1",
        suffixes=("", "_profile"),
    )
    np.testing.assert_allclose(t.score_profile, t.score, atol=1e-12, rtol=0)
    np.testing.assert_allclose(t.direct, t.l_all, atol=1e-12, rtol=0)
    emit(
        "overlap.csv",
        t[
            [
                "key",
                "name",
                "level",
                "old_high",
                "h_all",
                "old_low",
                "combined_direct",
                "l_all",
                "old_cut",
                "plate_cut",
                "old_over",
                "plate_over",
                "l_repeat",
            ]
        ],
        check,
    )
    row = []
    for method in rules:
        order = t.sort_values([method, "key"], ascending=[False, True]).head(10)
        row.append(
            dict(
                method=method,
                available=len(t),
                n=len(order),
                earlier_hits=int(order.old_over.sum()),
                aggregate_hits=int(order.plate_over.sum()),
                repeat_hits=int(order.l_repeat.sum()),
                **error(t[method].to_numpy(), t.score.to_numpy()),
                plate_rank=rho(t[method].to_numpy(), t.l_all.to_numpy()),
            )
        )
    emit("earlier_methods.csv", pd.DataFrame(row), check)
    out = {
        "study": STUDY,
        "n": len(t),
        "excluded": list(x[x.level.isna()].name),
        "earlier_cut": float(cut),
        "plate_cut": CUT,
        "earlier": int(t.old_over.sum()),
        "now": int(t.plate_over.sum()),
        "repeat": int(t.l_repeat.sum()),
        "both": int((t.old_over & t.plate_over).sum()),
        "confirmed": int((t.old_over & t.l_repeat.eq(1)).sum()),
        "rho": rho(t.old_low.to_numpy(), t.l_all.to_numpy()),
        "combined": rho(t.combined_direct.to_numpy(), t.l_all.to_numpy()),
    }
    e.public(HERE / "overlap.json", out, check)
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
