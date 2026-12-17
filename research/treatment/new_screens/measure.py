"""Apply locked readouts once to the listed medicines. Keep failed and incomplete comparisons."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import HERE, digest, emit, read
from scores import GROUP, compare, results


def verify():
    for file in ("INPUT.sha256", "LOCK.sha256"):
        for line in (HERE / file).read_text().splitlines():
            sha, name = line.split(maxsplit=1)
            if digest(HERE / name) != sha:
                raise ValueError(name)


def evaluate(plan, plate, agg):
    a = results(plan[plan.stage.eq("listed")], plate, agg)
    cuts = read("cutoffs.csv").set_index(["view", "site"])
    for k in cuts.index.get_level_values(0).unique():
        limit = a.site.map(cuts.loc[k].cut)
        a["pass_" + k] = (a[k] > limit) & (a["min_" + k] > limit)
    threshold = a.site.map(cuts.loc["direct"].cut)
    strict = a.site.map(cuts.loc["direct"].control95)
    a["pass_complete"] = a.pass_direct & a.planned.eq(a.observed)
    a["pass_fixed"] = a.direct.gt(0.05) & a.min_direct.gt(0.05)
    a["pass_control95"] = a.direct.gt(strict) & a.min_direct.gt(strict)
    a["agree"] = a.pass_direct & a.pass_separate
    a["eligible"] = a.observed.ge(2)
    a["one_plate_above"] = a.min_direct.gt(threshold) & a.observed.eq(1)
    a["plate_component"] = a.min_direct.gt(threshold) & a.eligible
    controls = read("controls.csv.gz")
    controls["above"] = controls.direct > controls.site.map(cuts.loc["direct"].cut)
    rate = controls.groupby(["site", "plate"]).above.mean().rename("rate")
    plate = plate.join(rate, on=["site", "plate"], validate="m:1")
    assert plate.rate.notna().all()
    plate["above"] = plate.direct > plate.site.map(cuts.loc["direct"].cut)
    a = a.join(
        plate.groupby(GROUP).rate.prod().rename("control_plates"),
        on=GROUP,
        validate="1:1",
    )
    a.loc[~a.eligible, "control_plates"] = np.nan
    return a, plate


def previous():
    x = read("../equal_repeats/levels.csv.gz")
    cols = [
        "key",
        "pert_dose",
        "direct",
        "separate",
        "plates",
        "strict_hit",
        "growth",
        "growth_clear",
        "growth_warning",
    ]
    return x[cols].rename(
        columns={c: ("dose" if c == "pert_dose" else "old_" + c) for c in cols[1:]}
    )


def join_old(z):
    y = previous()
    x = z.merge(y, on=["key", "dose"], how="left", validate="m:1")
    x["same_level"] = x.old_plates.notna()
    x["same_replicated"] = x.old_plates.ge(2)
    return x


def all_scores(root, check):
    verify()
    w = read("samples.csv.gz")
    plate, agg, _, _ = compare(root, w, "listed")
    a, plate = evaluate(read("schedule.csv.gz"), plate, agg)
    a = join_old(a)
    current = read("../parent_levels/current.csv")[
        ["key", "result", "gap", "free_peak_min_uM", "free_peak_max_uM"]
    ]
    a = a.merge(current, on="key", validate="m:1")
    a["within"] = a.dose.le(
        pd.to_numeric(a.free_peak_min_uM, errors="coerce")
    ) & a.dose.le(10)
    emit("levels.csv.gz", a, check)
    emit("plates.csv.gz", plate, check)
    print(
        a[a.specified & a.dose.le(10)]
        .groupby("site")[["eligible", "pass_direct", "pass_separate", "agree"]]
        .sum()
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    all_scores(a.root, a.check)
