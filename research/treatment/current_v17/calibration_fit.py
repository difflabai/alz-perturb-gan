"""Lock family-excluded scores and full predicted response hashes before grading."""

import argparse
import json

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import calibration_data as source
    from calibration_core import (
        FRACS,
        HERE,
        KEYS,
        MAIN,
        MEAN,
        MUST,
        PLANS,
        ROOT,
        ROUND,
        SCALAR,
        D,
        K,
        P,
        digest,
        emit,
        forecast,
        kernels,
        read,
        split,
        stamp,
    )
require_local(source, source.c)
LOCK = P / "lock.json"
FILENAMES = [
    "roster.csv",
    "splits.csv",
    "assay.csv",
    "hashes.csv",
    "scores.csv.gz",
    "orders.csv.gz",
]
FILES = [P / n for n in FILENAMES] + [ROUND / "picks.json", ROUND / "round.json"]
TITLE = {
    "osteo": "Osteoporosis · learning myeloid RNA",
    "copd": "COPD · learning airway RNA",
    "alz": "Alzheimer’s · learning neural RNA",
}[D]
ENDPOINT = {
    "osteo": "Myeloid RNA clears the noise, plate and cell share checks in all three donors.",
    "copd": "A positive direct airway RNA score in both lab measurements.",
    "alz": "A positive mean direct brain RNA score at both concentrations.",
}[D]
INFO = {
    "title": TITLE,
    "endpoint": ENDPOINT,
    "design": "Retrospective. Pick five in each of two held-out blocks. Remove related drugs from training.",
    "source": "research/treatment/current_v17/CALIBRATION_PLAN.md",
}


def fit_all(t, axis, views, y):
    if not np.isfinite(y).all() or y.shape != (len(t), len(axis)):
        raise ValueError("Unexpected assay dimension")
    mat = kernels(t, views)
    for block in sorted(t.block.unique()):
        for frac in FRACS:
            tr, te = split(t, block, frac)
            for k, x, score, err in forecast(t, tr, te, y[tr], views, mat, axis):
                yield block, frac, tr, te, k, x, score, err


def assignment(t):
    rows = []
    for block in sorted(t.block.unique()):
        for frac in FRACS:
            tr, te = split(t, block, frac)
            q = t[["sample", "id", "family"]].copy()
            q["role"] = "excluded"
            q.loc[te, "role"] = "held"
            q.loc[tr, "role"] = "train"
            rows.append(q.assign(block=block, fraction=frac))
    return pd.concat(rows, ignore_index=True)


def records(t, axis, views, y):
    frames = []
    hashes = []
    for block, frac, tr, te, k, x, score, err in fit_all(t, axis, views, y):
        args = {"block": block, "fraction": frac, "method": k}
        q = t.iloc[te][["sample", "id", "name", "key", "um", "family"]].copy()
        if np.any(~np.isfinite(score)):
            raise ValueError("Nonfinite prediction")
        frames.append(q.assign(score=score, **args))
        hashes.append(
            dict(
                **args,
                genes=0 if x is None else len(axis),
                training=len(tr),
                families=t.family.iloc[tr].nunique(),
                held=len(te),
                parents=t.key.iloc[te].nunique(),
                held_families=t.family.iloc[te].nunique(),
                scalar_error=err,
                training_sha=digest(y[tr]),
                output_sha=digest(x if x is not None else score),
                score_sha=digest(score),
            )
        )
    return pd.DataFrame(hashes), pd.concat(frames, ignore_index=True)


def orders(z, t):
    col = ["block", "fraction", "method"]
    if (
        set(z.method) != set(KEYS)
        or set(z.fraction) != set(FRACS)
        or z.duplicated(["sample", "fraction", "method"]).any()
        or not np.isfinite(z.score).all()
        or len(z) != len(t) * len(KEYS) * len(FRACS)
    ):
        raise ValueError("Invalid scores")
    for _, g in z.groupby(col):
        block = g.block.iloc[0]
        tv = t[t.block.eq(block)].set_index("sample", verify_integrity=True)
        gv = g.set_index("sample", verify_integrity=True)
        ids = ["id", "family", "key", "um", "name"]
        if set(tv.index) != set(gv.index) or not np.array_equal(
            tv[ids], gv.loc[tv.index, ids]
        ):
            raise ValueError("Assignment changed")
    # Numerical ties, in particular constant dose and intercept rules, resolve by ID.
    a = z.groupby([*col, "id", "family", "name", "key"], as_index=False).score.min()
    a["score"] = a.score.round(13)
    a = a.sort_values(
        [*col, "score", "id"],
        ascending=[True, True, True, False, True],
        ignore_index=True,
    )
    a["rank"] = a.groupby(col).cumcount() + 1
    a["picked"] = a["rank"] <= K
    if not a.groupby(col).picked.sum().eq(K).all():
        raise ValueError("Unequal slots")
    return a


def picks(ranks):
    result = {}
    for method, g in ranks[ranks.fraction.eq(1) & ranks.picked].groupby("method"):
        row = g.sort_values(["block", "rank"])
        if not row.id.is_unique or len(row) != K * 2 or row.block.nunique() != 2:
            raise ValueError("Invalid list")
        result[method] = row.id.tolist()
    if set(result) != set(KEYS):
        raise ValueError("Missing methods")
    return result


def receipt():
    local = [
        HERE / f
        for f in [
            "CALIBRATION_PLAN.md",
            "calibration_core.py",
            "calibration_data.py",
            "calibration_fit.py",
            "iteration_scope.py",
            "three_base.py",
        ]
    ]
    return {
        "plan": PLANS[D],
        "main": MAIN,
        "controls": MUST,
        "parent_code": stamp(source.c.base.L / "morphology/kernels.py"),
        "files": {
            str(f.relative_to(ROOT.parent)): stamp(f)
            for f in [*source.FILES, *local, *FILES]
        },
    }


def frozen():
    if receipt() != json.loads(LOCK.read_text()):
        raise ValueError("Forecast changed")
    t, splits, assay, h, rows, z = [read(P / n) for n in FILENAMES]
    if picks(z) != json.loads((ROUND / "picks.json").read_text()):
        raise ValueError("Changed picks")
    pd.testing.assert_frame_equal(assignment(t), splits, check_exact=True)
    pd.testing.assert_frame_equal(
        orders(rows, t), z, check_exact=True, check_dtype=False
    )
    if not (
        h.method.eq(MEAN).any()
        and h.method.eq(SCALAR).any()
        and h.method.eq(MAIN).any()
    ):
        raise ValueError("Missing baseline")
    return t, assay, h, rows, z


def load(args):
    t, g, axis, views = source.load()
    y, reps = source.measure(t, g, args)
    if not reps or any(
        a.shape != y.shape or b.shape != y.shape or not np.isfinite([a, b]).all()
        for a, b in reps
    ):
        raise ValueError("Missing repeat")
    return t, g, axis, views, y, reps


def assay_info(g, axis, views, y, reps):
    return pd.DataFrame(
        [
            dict(
                genes=len(g),
                gene_sha=source.c.hashlib.sha256("\n".join(g).encode()).hexdigest(),
                axis_sha=digest(axis),
                observed_sha=digest(y),
                repeats_sha=digest(np.asarray(reps)),
                **{k: digest(v) for k, v in views.items()},
            )
        ]
    )


def run(args):
    t, g, axis, views, y, reps = load(args)
    meta = assay_info(g, axis, views, y, reps)
    h, z = records(t, axis, views, y)
    ranked = orders(z, t)
    choices = picks(ranked)
    for file, val in zip(
        FILES, [t, assignment(t), meta, h, z, ranked, choices, INFO], strict=True
    ):
        emit(file, val, args.check)
    emit(LOCK, receipt(), args.check)
    frozen()
    print(
        D,
        len(z),
        "predictions",
        len(choices),
        "lists",
        len(choices[MAIN]),
        "slots",
        h.scalar_error.max(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source.arguments(p)
    p.add_argument("--check", action="store_true")
    run(p.parse_args())
