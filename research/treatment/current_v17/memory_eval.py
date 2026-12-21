"""Keep the reported slopes, adjusted last visits and attrition scenarios separate."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

from iteration_scope import local_imports, require_local

with local_imports():
    import memory_surveys as surveys
    import memory_trials as trials
    from memory_trials import CAL, CAN, HERE, LIS, P, publish, rank, stamp
require_local(rank, surveys, trials)
PAPER = P / "paper.csv"
BASE = P / "initial.csv"
ROUND = rank.ROUND
OUTPUT = ["visits.csv", "scenarios.csv", "graded.csv"]
LOCK = P / "evidence.json"
RANGES = {
    "retention": [(0, 100), (0, 1200)],
    "TMT B minus A": [(0, 300), (-300, 300)],
    "TMT B": [(0, 300)],
    "delayed recall": [(0, 12)],
}


def interval(gap, s, t):
    """Sensitivity to unknown correlation of two fitted means. Normal approximation only."""
    if not all(np.isfinite([gap, s, t])) or min(s, t) <= 0:
        raise ValueError("Invalid uncertainty")
    z = norm.ppf(0.975)
    width = z * (s + t)
    threshold = (s * s + t * t - (gap / z) ** 2) / (2 * s * t)
    return {
        "widest_low": gap - width,
        "widest_high": gap + width,
        "rho_needed": threshold,
    }


def compare(x, reg):
    finals = x[x.visit == "12 months"].copy()
    if (
        len(finals) != 7
        or len(x) != 19
        or x.duplicated(["measure", "visit"]).any()
        or set(x.trial) != {CAL}
    ):
        raise ValueError("Changed supplement")
    check = reg[reg.trial == CAL]
    if len(check) != 6 or set(check.measure) != {
        "TMT B minus A",
        "EXAMINER",
        "retention",
    }:
        raise ValueError("Missing end point")
    table = finals.set_index("measure", verify_integrity=True)
    for z in check.itertuples():
        col = "cand_se" if z.arm == CAN else "lis_se"
        if (
            z.statistic != "LEAST_SQUARES_MEAN"
            or z.visit != "12 months"
            or not np.array_equal(
                table.loc[z.measure, [z.arm, col]].values, [z.value, z.se]
            )
        ):
            raise ValueError("Registry differs from eTable 5")
    if not ((finals.low < finals.slope) & (finals.slope < finals.high)).all():
        raise ValueError("Reported intervals do not match")
    primary = ["TMT B minus A", "EXAMINER"]
    table.loc[primary, "holm"] = surveys.exams.holm(table.loc[primary, "p"].tolist())
    rows = []
    for name, v in table.iterrows():
        gap = v[CAN] - v[LIS]
        start = x[(x.measure == name) & (x.visit == "baseline")].iloc[0]
        rows.append(
            dict(
                measure=name,
                baseline_gap=start[CAN] - start[LIS],
                **v.to_dict(),
                last_gap=gap,
                **interval(gap, v.cand_se, v.lis_se),
            )
        )
    return pd.DataFrame(rows)


def scenarios(a, b, f, g, low, high, delta_a, delta_b):
    """All values are in the original units. Assume the adjusted estimates proxy completer means."""
    if not (
        0 <= f < 1 and 0 <= g < 1 and low <= min(a, b) <= max(a, b) <= high and a != b
    ):
        raise ValueError("Invalid scenario")
    sign = np.sign(a - b)
    gap = abs(a - b)

    def target(w):
        return gap / w if w > 0 else np.inf

    def test(da, db):
        return (
            a
            - b
            + f * np.clip(da, low - a, high - a)
            - g * np.clip(db, low - b, high - b)
        )

    l = test(low - a, high - b)
    u = test(high - a, low - b)
    both = target(f + g)
    ca = a - sign * target(f)
    li = b + sign * target(g)
    return {
        "lower": l,
        "upper": u,
        "reverses": l <= 0 <= u,
        "shift_equal": both,
        "possible_equal": low <= a - sign * both <= high
        and low <= b + sign * both <= high,
        "cand_alone": ca,
        "possible_cand": low <= ca <= high,
        "lis_alone": li,
        "possible_lis": low <= li <= high,
        "baseline_shift_a": delta_a,
        "baseline_shift_b": delta_b,
        "gap_if_baseline_shifts_repeat": test(delta_a, delta_b),
    }


def stress(t, f, baseline):
    x = f[f.trial == CAL].set_index("arm", verify_integrity=True)
    m = x.left / x.started
    q = baseline.set_index("measure", verify_integrity=True)
    out = []
    for name, ranges in RANGES.items():
        v = t.set_index("measure").loc[name]
        row = q.loc[name]
        for lo, hi in ranges:
            r = scenarios(
                v.candesartan,
                v.lisinopril,
                m[CAN],
                m[LIS],
                lo,
                hi,
                row.cand_left - row.cand_finished,
                row.lis_left - row.lis_finished,
            )
            out.append(
                dict(
                    measure=name,
                    minimum=lo,
                    maximum=hi,
                    start_gap=v.last_gap,
                    missing_cand=m[CAN],
                    missing_lis=m[LIS],
                    **r,
                )
            )
    return pd.DataFrame(out)


def grade(t, reg, pattern):
    c = reg[(reg.trial == CAL) & reg.measure.eq("retention")]
    if len(c) != 2 or not c.statistic.eq("LEAST_SQUARES_MEAN").all():
        raise ValueError("New information, re-evaluate under plan")
    ids = {v: k for k, v in rank.panel.IDS.items()}
    grades = pd.DataFrame([{"id": ids[d], "outcome": "unknown"} for d in [CAN, LIS]])
    graded = rank.selected(t).merge(grades, on="id", validate="many_to_one")
    if len(graded) != len(rank.METHODS):
        raise ValueError("Missing prediction")
    check = pattern[(pattern["first"] == CAN) & (pattern.second == LIS)]
    summary = check.groupby("method").agg(
        switches=("switched", "sum"), sensitive=("sensitive", "sum")
    )
    return grades, graded.join(summary, on="method").assign(
        matches_pilot=graded.choice.eq(CAN),
        raw_final_means=False,
        observed_endpoint_counts=False,
        advance=False,
    )


def receipt():
    a = [
        PAPER,
        BASE,
        rank.LOCK,
        surveys.REPORT,
        trials.LOCK,
        HERE / "memory_eval.py",
        *[P / n for n in OUTPUT],
        ROUND / "outcomes.csv",
    ]
    return {str(k.relative_to(HERE.parents[1])): stamp(k) for k in a}


def frozen():
    if json.loads(LOCK.read_text()) != receipt():
        raise ValueError("Changed evaluation")
    return [pd.read_csv(P / k, float_precision="round_trip") for k in OUTPUT]


def run(check):
    _, choices, pattern = rank.frozen()
    surveys.frozen()
    f, reg, _, _ = trials.frozen()
    t = compare(pd.read_csv(PAPER, float_precision="round_trip"), reg)
    sts = stress(t, f, pd.read_csv(BASE))
    grades, decisions = grade(choices, reg, pattern)
    for fn, v in zip(OUTPUT, [t, sts, decisions], strict=True):
        publish(P / fn, v, check)
    publish(ROUND / "outcomes.csv", grades, check)
    publish(LOCK, receipt(), check)
    frozen()
    print(
        t[["measure", "last_gap", "slope", "rho_needed", "holm"]].to_string(index=False)
    )
    print(
        sts[
            [
                "measure",
                "maximum",
                "lower",
                "upper",
                "shift_equal",
                "gap_if_baseline_shifts_repeat",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
