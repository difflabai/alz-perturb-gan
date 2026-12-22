"""Grade the locked molecular forecasts with equal weight per medicine and whole-family uncertainty."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import molecule_predict as p
require_local(p)
f, m, a, s, D, P = p.f, p.m, p.a, p.s, p.D, p.P
PRIMARY = "molecule"
REQUIRED = (*p.SIMPLE, "clinical", "rotated", "direct", "projected")
B = 10000
TOL = 1e-12
FINAL = 3000


def panels(df, cache):
    # Require the complete prediction ledger. Keep any failed fits visible and leave incomplete estimates unavailable.
    g = cache["individual"]
    combined = cache["forecasts"]
    runs = cache["runs"]
    if list(runs[["arm", "fold", "seed"]].itertuples(index=False, name=None)) != f.JOBS:
        raise ValueError("Unexpected fits")
    expected = 0
    for r in runs.itertuples():
        block = g[(g.arm == r.arm) & (g.fold == r.fold) & (g.seed == r.seed)]
        steps = [k for k in f.STEPS if r.status == "ok" or k < int(r.failed_at)]
        wanted = {(k, t) for k in steps for t in df.trial[df.fold == r.fold]}
        got = set(zip(block.step, block.trial, strict=True))
        if got != wanted or len(block) != len(wanted):
            raise ValueError("Absent or repeated trial")
        expected += len(wanted)
    if len(g) != expected:
        raise ValueError("Predictions for unknown runs")
    try:
        pd.testing.assert_frame_equal(
            p.combine(g).reset_index(drop=True),
            combined.reset_index(drop=True),
            check_dtype=False,
            check_exact=False,
            rtol=0,
            atol=TOL,
        )
    except AssertionError as err:
        raise ValueError("Combined forecast and seed records disagree") from err
    out = {}

    def emit(method, step, seed, frame, column):
        if frame.trial.duplicated().any():
            raise ValueError("Repeated contrast")
        ids = frame.merge(df[m.ID], how="inner", on=m.ID, validate="one_to_one")
        if len(ids) != len(frame) or not np.isfinite(frame[column]).all():
            raise ValueError("Label or value mismatch")
        key = method, step, seed
        if key in out:
            raise ValueError("Repeated rule")
        out[key] = frame.set_index("trial")[column].reindex(df.trial).to_numpy(float)

    for half in (False, True):
        frame = cache["baseline"].loc[cache["baseline"].half == half]
        if len(df) != len(frame):
            raise ValueError("Control coverage")
        for method in p.SIMPLE:
            emit(method + ("_half" if half else ""), 0, "both", frame, method)
    for arm in f.ARMS:
        for step in f.STEPS:
            for seed in (*a.SEEDS, "both"):
                q = combined if seed == "both" else g[g.seed == seed]
                frame = q[(q.arm == arm) & (q.step == step)]
                emit(arm, step, str(seed), frame, "pred")
                emit(arm + "_line", step, str(seed), frame, "line")
    return out


def error_rows(df, name, pred):
    x = df.reset_index(drop=True)
    ok = np.isfinite(pred)
    if np.isinf(pred).any():
        raise ValueError("Nonfinite forecast")
    d = pred - x.y.to_numpy()
    return x[m.ID].assign(
        method=name[0],
        step=name[1],
        seed=name[2],
        actual=x.y,
        estimate=pred,
        error=np.abs(d),
        bias=d,
        direction=np.where(ok, np.sign(x.y) == np.sign(pred), np.nan),
        available=ok,
    )


def aggregate(errors):
    # A single trial is never recovered by averaging only successful fits.
    keys = ["method", "step", "seed", "key", "drug", "family", "fold"]
    drugs = (
        errors.groupby(keys, sort=False)
        .agg(
            count=("actual", "size"),
            scored=("estimate", "count"),
            mae=("error", "mean"),
            bias=("bias", "mean"),
            direction=("direction", "mean"),
        )
        .reset_index()
    )
    cols = ["mae", "bias", "direction"]
    drugs.loc[drugs.scored != drugs["count"], cols] = np.nan
    score = (
        drugs.groupby(keys[:3], sort=False)
        .agg(
            trials=("count", "sum"),
            scored=("scored", "sum"),
            drugs=("key", "size"),
            covered=("mae", "count"),
            mae=("mae", "mean"),
            bias=("bias", "mean"),
            direction=("direction", "mean"),
        )
        .reset_index()
    )
    score.loc[score.covered != score.drugs, cols] = np.nan
    return drugs, score


def resampling(families):
    labels, index = np.unique(families, return_inverse=True)
    n = len(labels)
    if n < 2:
        raise ValueError("Need independent blocks")
    draws = np.random.default_rng(20261222).integers(0, n, size=(B, n))
    counts = np.zeros((B, n))
    np.add.at(counts, (np.arange(B)[:, None], draws), 1)
    w = counts[:, index]
    keep = labels[:, None] != np.asarray(families)[None, :]
    return labels, w / w.sum(1, keepdims=True), keep / keep.sum(1, keepdims=True)


def calibration(result):
    return bool(
        result["available"]
        and result["overall"]
        and result["each_seed"]
        and result["after_removal"]
        and result["upper"] < 0
    )


def comparisons(df, drugs):
    mapping = df.drop_duplicates("key")[["key", "drug", "family"]].sort_values("key")
    labels, w, omit = resampling(mapping.family)
    idx = mapping.key
    dct = {
        k: g.set_index("key").mae.reindex(idx).to_numpy()
        for k, g in drugs.groupby(["method", "step", "seed"], sort=False)
    }

    def vector(name, seed="both"):
        simple = name.removesuffix("_half") in p.SIMPLE
        return dct[name, 0 if simple else FINAL, "both" if simple else seed]

    tests = [(PRIMARY, k) for k in REQUIRED]
    tests.extend(
        [
            ("clinical", k)
            for k in (
                "zero",
                "origin",
                "nearby",
                "clinical_smooth",
                *(["identity"] if D == "alz" else []),
            )
        ]
    )
    tests.extend(
        [
            (PRIMARY, "molecule_smooth"),
            ("clinical_half", "clinical"),
            ("molecule_half", "molecule"),
            ("molecule_half", "clinical_half"),
        ]
    )
    tests.extend([("molecule_half", k + "_half") for k in p.SIMPLE])
    comparisons = []
    deleted = []
    gaps = []
    for first, other in tests:
        signed = vector(first) - vector(other)
        valid = bool(np.isfinite(signed).all())
        each = [vector(first, str(seed)) - vector(other, str(seed)) for seed in a.SEEDS]
        ok = valid and all(np.isfinite(x).all() for x in each)
        info = {
            "model": first,
            "control": other,
            "required": first == PRIMARY and other in REQUIRED,
            "available": bool(ok),
        }
        overall = float(vector(first).mean()) if valid else None
        baseline = float(vector(other).mean()) if valid else None
        lo, hi = np.quantile(w @ signed, [0.025, 0.975]) if valid else (None, None)
        rem = omit @ signed
        for label, x in zip(labels, rem, strict=True):
            deleted.append(
                {
                    "model": first,
                    "control": other,
                    "removed": label,
                    "difference": float(x),
                }
            )
        for row, gap in zip(mapping.itertuples(), signed, strict=True):
            gaps.append(
                {
                    "model": first,
                    "control": other,
                    "key": row.key,
                    "drug": row.drug,
                    "family": row.family,
                    "difference": gap,
                }
            )
        info.update(
            primary_mae=overall,
            control_mae=baseline,
            difference=float(signed.mean()) if valid else None,
            lower=lo,
            upper=hi,
            percent=100 * (1 - overall / baseline)
            if valid and baseline > TOL
            else None,
            better=int((signed < -TOL).sum()) if valid else None,
            tied=int((np.abs(signed) <= TOL).sum()) if valid else None,
            seed22=float(each[0].mean()) if ok else None,
            seed251=float(each[1].mean()) if ok else None,
            overall=bool(valid and baseline > TOL and overall <= 0.9 * baseline),
            each_seed=bool(ok and all(x.mean() < -TOL for x in each)),
            after_removal=bool(valid and np.all(rem < -TOL)),
        )
        info["passes"] = calibration(info)
        comparisons.append(info)
    return {
        "comparisons": pd.DataFrame(comparisons),
        "removals": pd.DataFrame(deleted),
        "gaps": pd.DataFrame(gaps),
    }


def decision(t):
    q = t[t.required]
    if (
        set(q.control) != set(REQUIRED)
        or len(q) != len(REQUIRED)
        or set(q.model) != {PRIMARY}
    ):
        raise ValueError("Missing control")
    return {
        "required": len(q),
        "available": int(q.available.sum()),
        "passes": int(q.passes.sum()),
        "qualified": bool(q.passes.all()),
    }


def diagnose(cache):
    # Effective sample size here describes generated support around the query, never patient support.
    g = cache["forecasts"]
    return (
        g.groupby(["arm", "step"], sort=False)
        .agg(
            trials=("trial", "size"),
            x_outside=("x_outside", "sum"),
            molecule_outside=("score_outside", "sum"),
            either_outside=("outside", "sum"),
            minimum=("support", "min"),
            median=("support", "median"),
        )
        .reset_index()
    )


def grade(df, cache):
    vs = panels(df, cache)
    errors = pd.concat([error_rows(df, k, v) for k, v in vs.items()], ignore_index=True)
    drugs, scores = aggregate(errors)
    checks = comparisons(df, drugs)
    return dict(
        errors=errors, by_drug=drugs, scores=scores, support=diagnose(cache), **checks
    )


def run(check):
    data, cache = p.locked()
    tables = grade(data, cache)
    for name, g in tables.items():
        s.save(P / (name + ".csv"), g.fillna("").to_dict("records"), check)
    result = decision(tables["comparisons"])
    s.store_json(
        P / "evaluation.json",
        {
            "frozen": s.digest(p.LOCK),
            "decision": result,
            "checks": {k: s.digest(P / (k + ".csv")) for k in tables},
        },
        check,
    )
    print(D, result)
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
