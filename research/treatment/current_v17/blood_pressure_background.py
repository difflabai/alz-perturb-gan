"""Pairwise follow-up for combinations with explicit, shared companion drugs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import blood_pressure_regimens as b
require_local(b, b.n, b.h)
h, n = b.h, b.n
fx, ex, r = h.fx, n.ex, h.rank
P, D, HERE = h.P, h.D, h.HERE
OUT = ("background", "background_checks", "background_comparison")
LOCK = P / "background.json"
PLAN = HERE / "BLOOD_PRESSURE_BACKGROUND.md"
KEY = ["first", "second"]
HOME = "follow_up"
EXAM = "exam"


def exam_rows(v, clusters, mode, info):
    chosen = v
    if mode == "year":
        chosen = v[v.RXDDAYS >= 365]
    if mode in ("earlier", "later"):
        chosen = v[v.cycle.isin(list(n.select.SET["split"])).eq(mode == "earlier")]
    g = b.shared(chosen, chosen.complete)
    row = dict(
        **info,
        check=mode,
        first_start=ex.safe((g["first"] == 1).sum()),
        second_start=ex.safe((g["first"] == 0).sum()),
    )
    if min((g["first"] == k).sum() for k in [1, 0]) < 50 and mode in (
        "all",
        "separate",
    ):
        return dict(**row, decision="few users")
    data = ex.check(g, clusters, "all" if mode == "separate" else mode, [])
    data["check"] = mode
    row.update(data)
    if mode == "all" and row["decision"] == "comparable":
        row.update(ex.missing_exam(g))
    return row


def household_rows(v, clusters, mode, info):
    read = "main" if mode == "separate" else mode
    g = h.split(v, read)
    risk, y = fx.endpoint(g, read)
    chosen = b.shared(g, risk & y.notna())
    data = fx.estimate(chosen, clusters, read, info)
    data["check"] = mode
    if "worst" in data:
        data["worst"] = (
            "regimen" if data["worst"].startswith("uses_regimen_") else data["worst"]
        )
    return data


def original(v, clusters, old, exam):
    prior = old.set_index(KEY, verify_integrity=True)
    key = "all" if exam else "main"
    for pair in h.PAIRS:
        group = h.pair(v, *pair)
        exp = prior.loc[pair]
        if exam:
            got = n.examine(v, clusters, *pair)[0]
        else:
            got = fx.estimate(group, clusters, key, {"kind": "common"})
        if got["decision"] != exp.decision:
            raise ValueError("Original outcome changed")
        if exp.decision == "comparable":
            for k in ("difference", "low", "high", "p"):
                np.testing.assert_allclose(got[k], float(exp[k]), rtol=0, atol=1e-10)


def wider(people, rx, clusters):
    if D != "copd":
        return
    previous = fx.HERE
    _, samples = h.base.assemble(people, rx)
    _, v = samples["losartan", "lisinopril"]
    for k in ("main", "stairs", "all_hospitals", "urgent"):
        table = h.read(previous / ("results.csv" if k == "main" else "checks.csv"))
        prior = table[
            (table["first"] == "losartan")
            & (table.second == "lisinopril")
            & (table.check == k)
        ]
        result = fx.estimate(v, clusters, k, {"kind": "wider"})
        if len(prior) != 1 or result["decision"] != "comparable":
            raise ValueError("Changed earlier analysis")
        for name in (
            "first_n",
            "second_n",
            "first_events",
            "second_events",
            "difference",
            "low",
            "high",
        ):
            np.testing.assert_allclose(
                float(result[name]), float(prior[name].iloc[0]), atol=1e-7, rtol=1e-7
            )


def decide(rows, exam):
    if [(r["first"], r["second"]) for r in rows] != list(h.PAIRS):
        raise ValueError("Missing pair")
    corrected = ex.holm(
        [q["p"] if q["decision"] == "comparable" else 1.0 for q in rows]
    )
    for row, p in zip(rows, corrected, strict=True):
        good = row["decision"] == "comparable"
        winner = (
            r.winner(
                row["first"], row["second"], (1 if exam else -1) * row["difference"]
            )
            if good
            else "unknown"
        )
        ok = (
            good
            and winner != "tie"
            and row["stable"]
            and p < 0.05
            and row["low"] * row["high"] > 0
        )
        yield dict(
            **row,
            holm=p if good else "",
            point=winner,
            supported=winner if ok else "unknown",
        )


def variants(first, extra, exam):
    labels = [*n.MODES[1:], "separate"] if exam else [*h.ALL[1:], "separate"]
    if [q["check"] for q in extra] != labels:
        raise ValueError("Incomplete robustness checks")
    if first["decision"] != "comparable":
        return {"stable": False, "missing": "", "opposite": ""}
    other = [x["difference"] if x["decision"] == "comparable" else None for x in extra]
    if exam:
        other.extend(
            first[k] for k in ("missing_low", "missing_high", "second_measure")
        )
    missing = sum(q is None for q in other)
    opposite = sum(q is not None and q * first["difference"] <= 0 for q in other)
    return {
        "stable": not missing and not opposite,
        "missing": missing,
        "opposite": opposite,
    }


def analyze(people, rx, clusters, previous, exam, values=None):
    sample, old = b.roster(people, rx, exam)
    if exam:
        old = ex.attach(old, values)
        # A user can be eligible for different pairs, but only once for a single target.
        sample = pd.concat(
            [ex.attach(g, values) for _, g in sample.groupby("drug", sort=False)],
            ignore_index=True,
        )
    else:
        wider(people, rx, clusters)
    original(old, clusters, previous, exam)
    main = []
    checks = []
    key = n.select.KEYS if exam else h.base.KEY
    for a, z in h.PAIRS:
        info = {
            "survey": EXAM if exam else HOME,
            "kind": "background",
            "first": a,
            "second": z,
            "primary": (a, z) == h.PRIMARY,
        }
        rows = []
        for mode in (*(n.MODES if exam else h.ALL), "separate"):
            g = b.contrast(sample, a, z, key, mode == "separate")
            row = (exam_rows if exam else household_rows)(g, clusters, mode, info)
            if "least_balanced" in row and row["least_balanced"].startswith(
                "uses_regimen_"
            ):
                row["least_balanced"] = "regimen"
            rows.append(row)
        main.append({**rows[0], **variants(rows[0], rows[1:], exam)})
        checks.extend(rows[1:])
    print(
        D,
        info["survey"],
        pd.Series([q["decision"] for q in main]).value_counts().to_dict(),
        flush=True,
    )
    return pd.DataFrame(decide(main, exam)), pd.DataFrame(checks)


def compare(main, originals, calls):
    for survey, df in originals.items():
        current = main.loc[main.survey == survey]
        if list(current[KEY].itertuples(index=False, name=None)) != list(
            h.PAIRS
        ) or list(df[KEY].itertuples(index=False, name=None)) != list(h.PAIRS):
            raise ValueError("Pair identity")
        for u, w in zip(current.itertuples(), df.itertuples(), strict=True):
            current_ok = u.decision == "comparable"
            past_ok = w.decision == "comparable"
            note = (
                "retained"
                if current_ok and past_ok
                else "new"
                if current_ok
                else "lost"
                if past_ok
                else "unavailable"
            )
            group = calls[
                (calls["first"] == u.first)
                & (calls.second == u.second)
                & (calls.level == 1000)
                & (calls.tag == "named")
                & (calls.method == "balanced")
            ]
            by = group.set_index("profile", verify_integrity=True).pick
            if set(by.index) != set(r.PROFILES):
                raise ValueError("Missing baseline")
            result = {
                "survey": survey,
                "first": u.first,
                "second": u.second,
                "primary": u.primary,
                "coverage": note,
                "original": w.decision,
                "current": u.decision,
                "previous_point": w.point,
                "point": u.point,
                "supported": u.supported,
            }
            for arm, pick in by.items():
                result[arm] = pick
                result[arm + "_point"] = n.e.compare((u.first, u.second), pick, u.point)
                result[arm + "_supported"] = n.e.compare(
                    (u.first, u.second), pick, u.supported
                )
            yield result


def proof():
    paths = [
        Path(__file__),
        Path(b.__file__),
        PLAN,
        h.RECEIPT,
        n.LOCK,
        r.LOCK,
        *(P / (k + ".csv") for k in OUT),
    ]
    if D == "copd":
        paths.extend([fx.HERE / "results.csv", fx.HERE / "checks.csv"])
    return {
        "project": D,
        "files": {str(p.relative_to(HERE.parent)): h.stamp(p) for p in paths},
    }


def frozen():
    if json.loads(LOCK.read_bytes()) != proof():
        raise ValueError("Changed files")
    return {k: h.read(P / (k + ".csv")) for k in OUT}


def run(cache, meps, check):
    inputs = {EXAM: n.frozen()["exams"], HOME: h.frozen()["results"]}
    calls = r.frozen()["calls"]
    n.sources(cache)
    data = n.select.cohorts(cache)
    a, ac = analyze(
        *data, inputs[EXAM], True, n.select.read_module(cache, n.select.SET["exam"])
    )
    del data
    fx.verify(meps)
    people, rx, clusters = fx.inputs(meps, True)
    f, fc = analyze(fx.supplement(meps, people), rx, clusters, inputs[HOME], False)
    results = pd.concat([f, a], ignore_index=True)
    detail = pd.concat([fc, ac], ignore_index=True)
    out = {
        "background": results,
        "background_checks": detail,
        "background_comparison": pd.DataFrame(compare(results, inputs, calls)),
    }
    for k, t in out.items():
        if set(t) & set(
            h.base.KEY
            + n.select.KEYS
            + ["age", "year", "SDMVPSU", "SDMVSTRA", "companions", "combo"]
        ):
            raise ValueError("No person records")
        h.publish(P / (k + ".csv"), t, check)
    h.publish(LOCK, proof(), check)
    frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("meps", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
