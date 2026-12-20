"""After ranking, track early positives through every later measurement we can match."""

import argparse

import numpy as np
import pandas as pd

import amyloid_eval as ev
from amyloid_fit import ROOT, a, s

LATER = "3bd9895d7e8902bf93fd14c1fabb46cce1fa47a76f510fdceb468d6758fbe7c6"
CONFIRM = ["confirm_tau1", "confirm_tau2", "confirm_viability1", "confirm_viability2"]


def check(t):
    t = t.copy()
    i = t[CONFIRM].notna()
    if (i.any(axis=1) != i.all(axis=1)).any():
        raise ValueError("Incomplete confirmation")
    t["tau_later_measured"] = i.all(axis=1)
    t["tau_initial"] = t[a.TAU].lt(-2) & t[a.ATP].ge(-1)
    for j in (1, 2):
        t[f"later_{j}"] = t[f"confirm_tau{j}"].lt(-2) & t[f"confirm_viability{j}"].ge(
            -1
        )
    repeat = t.later_1 & t.later_2
    np.testing.assert_array_equal(t.confirmation_repeat_positive.eq(True), repeat)
    t["tau_later"] = np.select(
        [~t.tau_later_measured, repeat], ["unknown", "pass"], default="miss"
    )
    t["amyloid_later"] = np.select(
        [t.retest_hit, t.retest_miss], ["pass", "miss"], default="unknown"
    )
    t["all_early"] = t.joint & t.tau_initial
    t["all_repeat"] = t.all_early & t.repeated & repeat
    t["open"] = (
        t.all_early & ~t.retest_miss & (~t.tau_later_measured | repeat) & ~t.all_repeat
    )
    return t.drop(columns=["confirmation_repeat_positive", "later_1", "later_2"])


def run(verify):
    t = a.inputs()
    records = a.RAW / "results/confirmation_subset.csv"
    if s.stamp(records) != LATER:
        raise ValueError("Changed source")
    later = s.table(records)[
        ["parent", "cas", *CONFIRM, "confirmation_repeat_positive"]
    ]
    if later[CONFIRM].isna().any().any() or not later.parent.is_unique:
        raise ValueError("Invalid later table")
    z = ev.outcomes(t)[1]
    pd.testing.assert_frame_equal(z, s.table(ROOT / "outcomes.csv"), check_dtype=False)
    if not np.array_equal(t.key, z.key):
        raise ValueError("Drug order")
    v = a.backgrounds(t)
    data = pd.concat([z, t[["cas", "parent"]], v[[a.ATP, a.TAU]]], axis=1)
    row = data.merge(
        later, how="left", on="parent", validate="one_to_one", suffixes=("", "_other")
    )
    if (row.cas_other.notna() & row.cas.ne(row.cas_other)).any():
        raise ValueError("Registry mismatch")
    full = check(row.drop(columns=["cas_other"]))
    reported = s.table(s.WIDE / "outcomes.csv").set_index("key", verify_integrity=True)
    np.testing.assert_array_equal(full.tau_initial, reported.loc[full.key, "hit"])
    out = full[full.tau_initial | full.joint].sort_values(
        ["all_early", "tau_initial", "primary"], ascending=[False, False, True]
    )
    counts = []
    for label, sel in [("all", full), ("one unchanged", full[full.strict])]:
        early = sel[sel.tau_initial]
        data = {
            "group": label,
            "parents": len(sel),
            "early_tau": len(early),
            "later_tau": early.tau_later_measured.sum(),
            "early_and_later_tau": early.tau_later.eq("pass").sum(),
            "joint": sel.joint.sum(),
            "peptide": sel.peptide.sum(),
            "failed_cell_check": sel.failed_cell_check.sum(),
            "peptide_after_tau": early.peptide.sum(),
            "early_both": sel.all_early.sum(),
            "repeat_amyloid": sel.repeated.sum(),
            "both_and_repeat_amyloid": early.repeated.sum(),
            "both_and_repeat_tau": early[early.joint].tau_later.eq("pass").sum(),
            "both_repeated": sel.all_repeat.sum(),
            "both_unresolved": sel.open.sum(),
        }
        counts.append(data)
    s.save(ROOT / "followup.csv", out, verify)
    s.save(ROOT / "intersection.csv", pd.DataFrame(counts), verify)
    print(len(out), len(full), full.tau_later_measured.sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
