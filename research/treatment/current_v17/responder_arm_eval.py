"""Compare a fit to the two arm means with a fit to the difference alone."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import responder_arms as arms
    import responder_eval as main
    from linked_fit import HERE, publish, read, stamp
require_local(arms, main)
METHOD = main.METHOD
CONTROL = [
    "previous",
    "zero",
    "origin",
    "local",
    "arm_near",
    "arm_line",
    "arm_shape",
    "smooth_linear_3000",
    "normal",
] + (["entropy"] if main.STUDY == "alz" else [])
SIDES = arms.SIDES


def put(table, trial, reference, a, b):
    for side, t in zip(SIDES, (a, b), strict=True):
        if set(t.index) != set(trial) or not t.index.is_unique:
            raise ValueError("Missing arm")
        table[side + "_" + reference] = t.loc[trial].to_numpy()
    table[reference] = table["left_" + reference] - table["right_" + reference]


def merge(old, b, f):
    keep = [
        "trial",
        "key",
        "drug",
        "scope",
        "x",
        "y",
        "left_pct",
        "right_pct",
        "left_mean",
        "right_mean",
        "zero",
        "origin",
        "local",
        "normal",
        "left_normal",
        "right_normal",
        METHOD,
    ]
    if main.STUDY == "alz":
        keep += ["entropy", "left_entropy", "right_entropy"]
    t = old[keep].copy().rename(columns={METHOD: "previous"})
    cols = ["trial", "key", "drug", "scope", "x", "left_mean", "right_mean"]
    t = t.merge(b[cols + ["minimum", "maximum", "within"]], on=cols, validate="1:1")
    if len(t) != len(b) or len(t) != len(old) or not t.key.eq(t.scope).all():
        raise ValueError("Wrong comparison")
    trial = t.trial
    names = ["previous", "zero", "origin", "local", "normal"] + (
        ["entropy"] if main.STUDY == "alz" else []
    )
    for name, raw in [
        ("arm_near", "pred"),
        ("arm_line", "line"),
        ("arm_shape", "monotone"),
    ]:
        put(t, trial, name, *(b.set_index("trial")[s + "_" + raw] for s in SIDES))
        names.append(name)
    arm_names = ["normal", "arm_near", "arm_line", "arm_shape"] + (
        ["entropy"] if main.STUDY == "alz" else []
    )
    for method in arms.ARMS:
        for step in arms.STEPS:
            sample = f[(f.method == method) & (f.step == step)]
            if len(sample) != len(t) * len(arms.previous.SEEDS) or set(
                zip(sample.trial, sample.scope, strict=True)
            ) != set(zip(t.trial, t.scope, strict=True)):
                raise ValueError("Unexpected held groups")
            for k, tag in [("pred", "_"), ("line", "_linear_")]:
                name = method + tag + str(step)
                if k == "line" and (method != "smooth" or step != max(arms.STEPS)):
                    continue
                arr = []
                for s in SIDES:
                    m = sample.pivot(index="trial", columns="seed", values=s + "_" + k)
                    if (
                        set(m.columns) != set(arms.previous.SEEDS)
                        or m.isna().any().any()
                    ):
                        raise ValueError("Missing seed")
                    arr.append(m)
                put(t, trial, name, *(m.mean(axis=1) for m in arr))
                names.append(name)
                arm_names.append(name)
                if name == METHOD:
                    for seed in arms.previous.SEEDS:
                        tag = name + "_" + str(seed)
                        put(t, trial, tag, *(m[seed] for m in arr))
                        names.append(tag)
                        arm_names.append(tag)
    if not set(CONTROL) <= set(names) or len(set(names)) != len(names):
        raise ValueError("Wrong methods")
    if not np.isfinite(t[names].to_numpy()).all():
        raise ValueError("Missing forecasts")
    t["direction"] = np.sign(t.x) * np.sign(t.y)
    return t, names, arm_names


def diagnose(t, ls, scope):
    out = []
    for name in ls:
        a = t["left_" + name] - t.left_pct
        b = t["right_" + name] - t.right_pct

        def avg(v, t=t):
            return v.groupby(t.key).mean().mean()

        if not (
            t["left_" + name].between(0, 100).all()
            and t["right_" + name].between(0, 100).all()
        ):
            raise ValueError("Invalid arm rate")
        np.testing.assert_allclose(a - b, t[name] - t.y, atol=1e-10)
        out.append(
            {
                "scope": scope,
                "method": name,
                "trials": len(t),
                "groups": t.key.nunique(),
                "arm_mae": avg((a.abs() + b.abs()) / 2),
                "arm_bias": avg((a + b) / 2),
                "difference_mae": avg((a - b).abs()),
                "same_direction_errors": int((a * b > 0).sum()),
                "gap_smaller_than_both_errors": int(
                    ((a - b).abs() < np.minimum(a.abs(), b.abs())).sum()
                ),
            }
        )
    return pd.DataFrame(out)


def assess(t, names, ls):
    results = {"errors": [], "by_group": [], "omission": [], "arms": []}
    info = {"scopes": {}}
    for name, q in [("all", t), ("within", t[t.within]), ("outside", t[~t.within])]:
        if q.empty:
            continue
        scores, groups, gaps, detail = main.score(q, names, name, references=CONTROL)
        results["errors"].append(scores)
        results["by_group"].append(groups)
        if len(gaps) > 1:
            results["omission"].append(gaps)
        results["arms"].append(diagnose(q, ls, name))
        info["scopes"][name] = detail
    files = {"graded": t}
    files.update({k: pd.concat(y, ignore_index=True) for k, y in results.items() if y})
    return files, info


def grade(check):
    main.grade(True)
    out = arms.out()
    f, _, b = arms.locked()
    t, names, ls = merge(read(arms.previous.OUT / "graded.csv"), b, f)
    files, info = assess(t, names, ls)
    for name, v in files.items():
        publish(out / (name + ".csv"), v, check)
    info.update(
        {
            "fit": stamp(out / "lock.json"),
            "code": {
                file: stamp(HERE / file)
                for file in ("responder_arm_eval.py", "responder_eval.py")
            },
            "prior": stamp(arms.previous.OUT / "evaluation.json"),
            "tables": {k: stamp(out / (k + ".csv")) for k in files},
        }
    )
    publish(out / "evaluation.json", info, check)
    print(info["scopes"]["all"], flush=True)
    return files


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    grade(args.check)
