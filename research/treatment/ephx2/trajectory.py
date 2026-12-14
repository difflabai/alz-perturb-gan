"""Exploratory checks on time and within-sample dependence. See SENSITIVITY.md."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from catalog import HERE, publish
from mouse import book, holm, measure, table


def conditional_latency(m):
    # First training day occurred under treatment. Report only a conditional association.
    rows = []
    for omitted in [None, *m.index]:
        d = m if omitted is None else m.drop(omitted)
        female = d.sex.eq("f").to_numpy(float)
        active = d.treat.eq("EC5026").to_numpy(float)
        design = np.column_stack(
            (np.ones(len(d)), female, active, active * female, d.Day1 - d.Day1.mean())
        )
        coef, _, rank, _ = np.linalg.lstsq(design, d.Day5, rcond=None)
        assert rank == 5
        rows.append(-coef[2] - 0.5 * coef[3])
    return pd.DataFrame(
        [
            {
                "day5_seconds_faster_conditional": rows[0],
                "omit_min": min(rows[1:]),
                "omit_max": max(rows[1:]),
            }
        ]
    )


def trajectory(folder):
    m = table(book(folder, 8), "Fig5g")
    assert len(m) == m.sample_ID.nunique() == 20
    d = m[["Day" + str(i) for i in range(1, 6)]]
    rows = [measure(m, d[c], c, "days", -1, True) for c in d]
    slope = d.values @ np.array([-2, -1, 0, 1, 2]) / 10
    rows.extend(
        [
            measure(m, slope, "slope_per_day", "trajectory", -1, True),
            measure(m, d.Day5 - d.Day1, "last_minus_first", "trajectory", -1, True),
        ]
    )
    b = table(book(folder, 15), "Extended Data Fig 6c")
    for matrix, g in b.groupby("sample"):
        vals = g.pivot(
            index=["Original.Name", "sex", "group"],
            columns="metabolite",
            values="Value",
        )
        assert vals.shape[1] == 8 and (vals > 0).all().all()
        k = measure(
            vals.reset_index().rename(columns={"group": "treat"}),
            np.log(vals).mean(axis=1),
            matrix,
            "log_products",
            -1,
        )
        k.update(
            ratio=np.exp(-k["difference"]),
            ratio_lower=np.exp(-k["high"]),
            ratio_upper=np.exp(-k["low"]),
        )
        rows.append(k)
    df = pd.DataFrame(rows)
    df["holm"] = df.groupby("family").p.transform(holm)
    return df, conditional_latency(m)


def families():
    out = []
    primary = pd.read_csv(HERE / "animals.csv")
    source = primary[primary.family.isin(["behavior", "published_day5"])][
        ["endpoint", "p"]
    ]
    for label, drop in [
        ("published", "latency_all_days"),
        ("all", "none"),
        ("primary", "latency_day5"),
    ]:
        d = source[~source.endpoint.eq(drop)]
        out.append(d.assign(family=label, holm=holm(d.p)))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    df, adj = trajectory(args.folder)
    weights = families()
    for name, data in [("timing", df), ("conditional", adj), ("families", weights)]:
        publish(name, data, args.write)
    print(
        df[
            [
                "endpoint",
                "difference",
                "low",
                "high",
                "p",
                "holm",
                "omit_min",
                "omit_max",
                "ratio",
                "ratio_lower",
                "ratio_upper",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )
    print(adj.round(4).to_string(index=False))
    print(weights.pivot(index="endpoint", columns="family", values="holm").round(5))
