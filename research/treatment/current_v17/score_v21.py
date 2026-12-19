"""Compare the locked predictions with donor-weighted distributions and differences."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from control_v21 import read, serialized
from diagnose import centers, empirical, measure, mix, norm
from fit_v21 import FOLDS, OUT, active, lock, reference
from inputs import external
from refit_inputs import restore
from v17 import HERE, SEEDS, STEPS

BASE = ("empirical", "pooled", "v17 alternating", "v17 separate")
ERRORS = ("contrast_error", "energy")
FINAL = STEPS[-1]


def comparison(score, methods):
    """Both metrics must improve in the same study. External evaluations stay separate."""
    expected = {*BASE, *methods}
    if (
        set(score.method) != expected
        or "held_out" not in set(score.cohort)
        or not methods
        or score[["cohort", "method", "updates", "fold", "seed"]].isna().any().any()
        or not np.isfinite(score[list(ERRORS)]).all().all()
    ):
        raise ValueError("Missing comparisons")
    result = []
    cols = ["cohort", "method", "updates", "fold"]
    for (_, method, step, _), x in score.groupby(cols):
        seeds = [0] if method in BASE[:2] else sorted(SEEDS)
        if sorted(x.seed) != seeds or step not in ([0] if seeds == [0] else STEPS):
            raise ValueError("Unequal budget")
    avg = score.groupby(cols, as_index=False)[list(ERRORS)].mean()
    n = (2 + (len(expected) - 2) * len(STEPS)) * len(FOLDS) * score.cohort.nunique()
    if (
        len(avg) != n
        or set(avg.fold) != set(FOLDS)
        or not np.isfinite(avg[list(ERRORS)]).all().all()
    ):
        raise ValueError("Incomplete results")
    t = avg[avg.updates.isin([0, FINAL])]
    for cohort, a in t.groupby("cohort"):
        for metric in ERRORS:
            v = a.pivot(index="fold", columns="method", values=metric)
            for method in methods:
                for base in BASE:
                    improve = v[base] - v[method]
                    wins = int((improve > 0).sum())
                    gain = improve.mean()
                    passes = (
                        (gain > 0 and wins > len(v) / 2)
                        if cohort == "held_out"
                        else gain > 0
                    )
                    result.append(
                        {
                            "cohort": cohort,
                            "method": method,
                            "reference": base,
                            "metric": metric,
                            "model_error": v[method].mean(),
                            "reference_error": v[base].mean(),
                            "reduction": gain,
                            "folds": len(v),
                            "wins": wins,
                            "passes": bool(passes),
                        }
                    )
    return pd.DataFrame(result)


def labelled(points):
    if points.shape != (2, 64, 8) or not np.isfinite(points).all():
        raise ValueError("Supports changed")
    return [(g, np.full(64, 1 / 64)) for g in points]


def gap(pair):
    c = centers(pair)
    return c[1] - c[0]


def collect(cache, source):
    lock()
    modes = active()
    methods = ["v21 " + m for m in modes]
    rows = []
    alignment = []
    previous = pd.concat(
        [read(HERE / "diagnostics.csv"), read(HERE / "independent_diagnostics.csv")],
        ignore_index=True,
    )
    previous["method"] = previous.method.replace(
        {
            "v17": "v17 alternating",
            "unified_v17": "v17 alternating",
            "separate": "v17 separate",
        }
    )
    for name in FOLDS:
        with np.load(
            cache / "current_v17" / "splits" / f"{name}.npz", allow_pickle=False
        ) as raw:
            sp = restore(raw)
        sp.validate()
        if sp.name != name or any(sp.signature() != reference(name, s) for s in SEEDS):
            raise ValueError("Changed donor projection")
        test = np.isin(sp.donor, sp.test)
        train = empirical(sp.coord[~test], sp.labels[~test], sp.donor[~test])
        panels = [
            ("held_out", sp.coord[test], sp.labels[test], sp.donor[test]),
            *external(source, sp),
        ]
        if {v[0] for v in panels} != set(previous.cohort):
            raise ValueError("Changed cohort")
        targets = {label: empirical(x, y, ids) for label, x, y, ids in panels}

        def record(method, seed, updates, pred, name=name, targets=targets):
            for label, truth in targets.items():
                rows.append(
                    dict(
                        fold=name,
                        cohort=label,
                        method=method,
                        seed=seed,
                        updates=updates,
                        **measure(truth, pred),
                    )
                )

        record(BASE[0], 0, 0, train)
        record(BASE[1], 0, 0, [mix(train)] * 2)
        for method, folder in [
            (BASE[2], HERE / "fit"),
            (BASE[3], HERE / "independent"),
            *((m, OUT) for m in methods),
        ]:
            directions = []
            for seed in SEEDS:
                prefix = method.split()[1] + "-" if folder == OUT else ""
                with np.load(
                    folder / f"{prefix}{name}-{seed}.npz", allow_pickle=False
                ) as state:
                    if (
                        state["training_sha256"].item() != sp.signature()
                        or state["seed"].item() != seed
                    ):
                        raise ValueError("Mismatched training")
                    for step in STEPS:
                        pred = labelled(state[f"support_{step}"])
                        record(method, seed, step, pred)
                    directions.append(gap(pred))
            a, b = directions
            ref = gap(train)
            scale = np.linalg.norm(ref)
            alignment.append(
                {
                    "fold": name,
                    "method": method,
                    "training_gap": scale,
                    "fraction_22": np.linalg.norm(a) / scale,
                    "fraction_251": np.linalg.norm(b) / scale,
                    "training_cosine_22": norm(a) @ norm(ref),
                    "training_cosine_251": norm(b) @ norm(ref),
                    "seed_agreement": norm(a) @ norm(b),
                }
            )
    scores = pd.DataFrame(rows)
    keys = ["fold", "cohort", "method", "seed", "updates"]
    first = previous.set_index(keys).sort_index()
    other = scores[scores.method.isin(BASE)].set_index(keys).sort_index()
    if not first.index.equals(other.index):
        raise ValueError("Missing comparator")
    np.testing.assert_allclose(first, other, rtol=1e-7, atol=1e-8, equal_nan=True)
    tests = comparison(scores, methods)
    return {
        "scores": scores,
        "learning": scores.groupby(["cohort", "method", "updates"], as_index=False)[
            list(ERRORS)
        ].mean(),
        "agreement": pd.DataFrame(alignment),
        "tests": tests,
    }


def run(tables, check):
    for name, v in tables.items():
        p = OUT / f"{name}.csv"
        if check:
            if p.read_bytes() != serialized(v):
                raise ValueError("Changed " + name)
        else:
            p.write_bytes(serialized(v))
    print(
        tables["learning"][tables["learning"].updates.isin([0, FINAL])].to_string(
            index=False
        )
    )
    print("Advance", tables["tests"].groupby("method").passes.all().to_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(collect(args.cache, args.source), args.check)
