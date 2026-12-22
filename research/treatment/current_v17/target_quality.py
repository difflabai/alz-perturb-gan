"""Re-fit the same predictors on the prespecified sensitivity subsets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import target_evaluate as e
require_local(e)
p, m, a, P, D = e.p, e.m, e.a, e.P, e.D
s, t, f = p.s, p.t, p.f
ARMS = ("clinical", "target", "measured")
JOBS = [(arm, k, seed) for arm in ARMS for k in range(m.K) for seed in p.SEEDS]
FIELDS = ["x_active_n", "x_control_n", "y_active_n", "y_control_n"]
PLAN = p.HERE / "TARGET_QUALITY.md"
OUT = P / "quality"
HOLD = OUT / "inputs.json"
LOCK = OUT / "review.json"
N = {"copd": 42, "osteo": 13, "alz": 36}[D]
REASONS = {"copd": "NCT03615040", "osteo": "LOFT", "alz": "NCT05310071"}


def rule(n):
    if len(n) != 4 or any(int(v) != v or v <= 0 for v in n):
        raise ValueError("Check denominators")
    return min(n) >= 30 and all(
        5 * min(u, v) >= 4 * max(u, v) for u, v in zip(n[:2], n[2:], strict=True)
    )


def inputs(check=True):
    x = m.freeze()
    tab = x[["trial", "key", "drug", "fold", "family", "covered", "structure"]].copy()
    if D == "osteo":
        tab["retain"] = tab.trial.ne("LOFT")
    else:
        sizes = a.read(a.OUT / "pairs.csv")[["trial", *FIELDS]]
        tab = tab.merge(sizes, on="trial", validate="1:1")
        tab["retain"] = list(map(rule, tab[FIELDS].to_numpy()))
    sub = x.loc[x.trial.isin(tab.loc[tab.retain, "trial"])].copy()
    if len(tab) != len(x) or len(sub) != N or REASONS[D] in set(sub.trial):
        raise ValueError("Changed eligibility")
    for k in range(m.K):
        tr, ho = m.split(sub, k)
        for arm in ARMS:
            t.encode(tr, ho, t.ARMS[arm])
        if len(tr) + len(ho) != len(sub):
            raise ValueError("Split coverage")
    files = [
        Path(__file__),
        PLAN,
        m.LOCK,
        p.HERE / "target_predict.py",
        p.HERE / "target_fit.py",
    ]
    out = OUT / "eligibility.csv"
    a.publish(out, tab, check)
    a.publish(
        HOLD, {str(k.relative_to(p.HERE)): s.digest(k) for k in [*files, out]}, check
    )
    return sub


def baseline(x):
    rows = []
    for k in range(m.K):
        train, held = m.split(x, k)
        held = p.extend(held, k)
        z = held[m.ID + ["x", "covered"]].copy()
        z["zero"] = 0.0
        data = t.encode(train, held, None)
        z["origin"] = p.line(data)[0]
        z["nearby"] = p.p.estimate(data, drugs=train.key.nunique()).pred.to_numpy()
        if D == "alz":
            z["identity"] = held.x
        for col in m.INPUTS:
            q = t.encode(train, held, col)
            z["line_" + col] = np.where(held.covered, p.line(q)[0], z.origin)
        rows.append(z)
    return pd.concat(rows, ignore_index=True)


def replay(root, x):
    rec, frames, blocks = [], [], []
    for job in JOBS:
        r, u, v = p.check_one(root, x, *job)
        rec.append(r)
        frames.extend(u)
        blocks.extend(v)
    tab = p.policy(pd.concat(blocks, ignore_index=True))
    avg = p.combine(tab)
    pred = baseline(x)
    for arm in ARMS:
        estimates = avg[avg.step.eq(p.FINAL) & avg.arm.eq(arm)].set_index(
            "trial", verify_integrity=True
        )
        pred[arm] = pred.trial.map(estimates["mean"])
        if pred[arm].isna().any() and all(r["status"] == "ok" for r in rec):
            raise ValueError("Incomplete forecasts")
    if "y" in pred or not pred.trial.is_unique:
        raise ValueError("Incorrect prediction table")
    if set(pred.trial) != (set(x.trial) | ({"NCT00089674"} if D == "osteo" else set())):
        raise ValueError("Missing case")
    return [pd.DataFrame(rec), pd.DataFrame(frames), tab, pred]


def digest(files):
    return {str(k.relative_to(p.HERE)): s.digest(k) for k in files}


def recover(root, check):
    tabs = replay(root, inputs())
    files = []
    for key, tab in zip(
        ["runs", "history", "individual", "predictions"], tabs, strict=True
    ):
        path = OUT / (key + ".csv")
        a.publish(path, tab, check)
        files.append(path)
    a.publish(OUT / "forecasts.json", digest([HOLD, *files]), check)
    print(D, len(tabs[0]), "runs", len(tabs[1]), "verified checkpoints")


def verify(lock):
    for k, v in json.loads(lock.read_text()).items():
        if s.digest(p.HERE / k) != v:
            raise ValueError("Changed source " + k)


def study():
    sub = inputs()
    verify(OUT / "forecasts.json")
    e.run(True)
    old = pd.read_csv(P / "comparisons.csv", float_precision="round_trip")
    pred = pd.read_csv(OUT / "predictions.csv", float_precision="round_trip")
    truth = e.truth(sub)
    refit = pred.merge(truth, on="trial", validate="1:1")
    kept = old[old.trial.isin(refit.trial)].copy()
    if len(kept) != len(refit) or len(kept) != len(pred) or len(kept) != len(truth):
        raise ValueError("Lost records")
    check_fields = m.ID + ["x", "covered", "external", "y", "structure"]
    pd.testing.assert_frame_equal(
        kept[check_fields].sort_values("trial").reset_index(drop=True),
        refit[check_fields].sort_values("trial").reset_index(drop=True),
    )
    results = []
    variables = [*p.SIMPLE, *ARMS]
    for source, data in [("earlier", kept), ("refit", refit)]:
        base = data[data.covered & ~data.external]
        groups = [("target", base), ("added", base[~base.structure])]
        if D == "osteo":
            groups.append(("outside", data[data.external]))
        for scope, g in groups:
            if g.empty:
                raise ValueError("No test cases")
            results.extend(
                {"source": source, **r} for r in e.summary(scope, g, variables)
            )
    joined = refit.merge(
        kept[["trial", *variables]],
        on="trial",
        validate="1:1",
        suffixes=("", "_earlier"),
    )
    return [joined, pd.DataFrame(results)]


def run(check):
    files = [OUT / "comparisons.csv", OUT / "errors.csv"]
    for file, tab in zip(files, study(), strict=True):
        a.publish(file, tab, check)
    a.publish(LOCK, digest([e.LOCK, OUT / "forecasts.json", *files]), check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["prepare", "fit", "predict", "grade"])
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--root", type=Path)
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--part", type=int, nargs=2)
    args = cli.parse_args()
    if args.action == "prepare":
        z = inputs(args.check)
        print(D, len(z), z.key.nunique(), len(JOBS))
    elif args.action == "grade":
        run(args.check)
    else:
        if not args.root or not args.wheel:
            cli.error("Use --wheel and --root")
        f.setup()
        a.release.audit(args.wheel)
        if args.action == "predict":
            recover(args.root, args.check)
        else:
            if (
                not args.part
                or not 0 <= args.part[0] < args.part[1] <= len(JOBS)
                or args.check
            ):
                cli.error("Use --part INDEX COUNT")
            i, n = args.part
            x = inputs()
            for job in JOBS[i::n]:
                t.fit(args.root, x, *job)
