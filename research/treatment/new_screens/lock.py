"""Freeze dose and sample choices, calibrated thresholds and 33 common lists before scoring candidates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import BASE, CONTROL, emit, read
from design import SCENARIOS, calibration, choose, match_panel, proposals, schedule
from scores import accepted, compare, results


def thresholds(dev, controls):
    rows = []
    for site, g in dev.groupby("site"):
        idx = g.observed.ge(2)
        if idx.sum() < 15:
            raise ValueError("insufficient development support " + site)
        for k in controls.columns[3:]:
            a = g.loc[idx, k]
            b = controls.loc[controls.site.eq(site), k]
            assert a.notna().all() and b.notna().all()
            rows.append(
                {
                    "site": site,
                    "view": k,
                    "total": len(g),
                    "drugs": len(a),
                    "families": g.loc[idx, "family"].nunique(),
                    "controls": len(b),
                    "p90": a.quantile(0.90),
                    "cut": max(0.05, a.quantile(0.90)),
                    "control95": b.quantile(0.95),
                }
            )
    return pd.DataFrame(rows)


def lock(root, check):
    w = read(root / "samples.csv.gz")
    intro = json.loads((BASE / "repurpose/freeze.json").read_text())
    study = intro["study"]
    assert intro["release"] == "0.18.1"
    prod = read("../parent_levels/current.csv")
    dev = w.role.eq("development")
    allowed = w.studies.str.split("|", regex=False).apply(lambda v: study in v)
    assert (allowed == (w.key.isin(prod.loc[prod.gap.ne("material"), "key"]))).all()
    assert not set(w.loc[dev, "family"]) & set(w.loc[allowed, "family"])
    w = w[dev | w.key.isin(prod.key) | w.type.eq(CONTROL)].copy()
    assert (
        not w.duplicated(["site", "code"]).any()
        and not w.duplicated(["site", "plate", "well"]).any()
    )
    w["stage"] = np.select(
        [
            w.qc.eq("caution"),
            w.role.eq("development"),
            w.type.eq(CONTROL),
            w.studies.eq(""),
        ],
        ["caution", "development", CONTROL, "held"],
        default="listed",
    )
    # Lock metadata choices before any count-based exclusions.
    plan = schedule(w)
    tab = {k: match_panel(plan[plan.stage.eq("listed")], k) for k in SCENARIOS}
    pairs = choose(tab, prod)
    pool, picks = proposals(tab)
    samples = accepted(w)
    plate, agg, controls, cov = compare(root, samples, "development")
    dev_scores = results(calibration(plan), plate, agg)
    cuts = thresholds(dev_scores, controls)
    for name, data in [
        ("archive.csv", read(root / "archive.csv")),
        ("samples.csv.gz", samples),
        ("schedule.csv.gz", plan),
        ("directions.csv", cov),
        ("pairs.csv", pairs),
        ("picks.json", json.dumps(picks, indent=2) + "\n"),
        ("roster.csv", pool),
        ("development.csv", dev_scores),
        ("controls.csv.gz", controls),
        ("cutoffs.csv", cuts),
    ]:
        emit(name, data, check)
    print(study, pool.groupby("panel").size().to_dict())
    print(
        cuts[cuts.view.eq("direct")][
            ["site", "drugs", "families", "cut", "control95"]
        ].to_string(index=False)
    )
    print(pairs[pairs.rule.eq("lower")].groupby("panel").size().to_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    lock(args.root, args.check)
