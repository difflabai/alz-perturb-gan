"""Stress tests after looking at the six-hour results. No change to primary scores."""

import argparse

import numpy as np
import pandas as pd

from donor_io import CACHE, cutoff, read, save, study, validate
from measure import add_score


def location(v):
    return ord(v[0]) - ord("A"), int(v[1:])


def check_positions():
    # Every plate has the same four positions for a drug within a phase.
    # This cannot separate an effect fixed to that location from the drug.
    n = read("neural_wells.csv.gz")
    n["phase"] = n.plate.str[3]
    with np.load(CACHE / "nerve_landmarks.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ids"], n.id)
        x = z["values"][:, z["strict"]]
        genes = z["genes"][z["strict"]]
    n["r"], n["c"] = zip(*map(location, n.well), strict=True)
    links = read("planned.csv").query("screen=='GSE119291'")
    c = n[n.kind == "vehicle"]
    out = []
    for name, drug, key, level in links[["name", "drug", "key", "level"]].itertuples(
        index=False, name=None
    ):
        q = n[(n.drug == drug) & (n.level == level) & n.kind.eq("test")]
        for i, row in q.iterrows():
            controls = c[c.batch == row.batch].copy()
            controls["dist"] = (controls.r - row.r) ** 2 + (controls.c - row.c) ** 2
            chosen = controls.sort_values(["dist", "well"]).iloc[:2]
            horizontal = controls[controls.r == row.r]
            other = n[
                (n.batch == row.batch) & (n.kind == "test") & (n.drug != row.drug)
            ]
            if len(other) < 60:
                raise ValueError("too few positions")
            for name2, ref in [
                ("nearest two vehicles", chosen),
                ("same row vehicles", horizontal),
                ("other drug wells", other),
            ]:
                if len(ref) < 1:
                    continue
                out.append(
                    (i, name, key, name2, len(ref), x[i] - x[ref.index].mean(axis=0))
                )
    ids, names, keys, labels, counts, delta = zip(*out, strict=True)
    a = n.loc[list(ids)].reset_index(drop=True)
    a["name"] = names
    a["key"] = keys
    a["controls"] = counts
    return add_score(a, np.stack(delta), genes, labels)


def summarize(s):
    s = s.assign(
        positive=s.direct.gt(0),
        hit=s.direct.gt(cutoff()),
        pg_positive=s.particle.gt(0),
        pg_hit=s.particle.gt(cutoff()),
    )
    keys = ["panel", "name", "key", "level", "variant"]
    rows = []
    for names, f in s.groupby(keys):
        if f.unit.duplicated().any():
            raise ValueError("reused donor")
        plates = f.groupby("plate").direct.mean()
        loo = [f[f.plate != i].direct.median() for i in plates.index if len(plates) > 1]
        rows.append(
            dict(zip(keys, names, strict=True))
            | {
                "lines": len(f),
                "plates": len(plates),
                "positions": f.well.nunique(),
                "controls_min": f.controls.min(),
                "positive": int(f.positive.sum()),
                "hits": int(f.hit.sum()),
                "pg_positive": int(f.pg_positive.sum()),
                "pg_hits": int(f.pg_hit.sum()),
                "median": f.direct.median(),
                "pg_median": f.particle.median(),
                "positive_plates": int(plates.gt(0).sum()),
                "min_leave_plate": min(loo, default=None),
                "max_leave_plate": max(loo, default=None),
            }
        )
    return pd.DataFrame(rows)


def run(prepare, check):
    validate()
    if prepare:
        save("position_wells.csv.gz", check_positions(), check)
    n = read("GSE119291_scores.csv.gz")
    a = n[(n.variant == "main") & (n.kind == "test")].merge(
        read("planned.csv")[["screen", "drug", "key", "level", "name"]],
        on=["screen", "drug", "level"],
        validate="m:1",
    )
    v = read("position_wells.csv.gz")
    t = summarize(pd.concat([a, v], ignore_index=True))
    save("positions.csv", t, check)
    f = t[(t.name == "vorinostat") & (t.panel.isin(["neural", "other neural", "A549"]))]
    print(
        study(),
        f[["panel", "variant", "positive", "hits", "median", "positive_plates"]]
        .round(4)
        .to_string(index=False),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    run(args.prepare, not args.write)
