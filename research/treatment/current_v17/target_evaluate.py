"""Evaluate forecasts at the drug level. Extra trials and uncovered inputs stay visible."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import target_predict as p
require_local(p, p.m, p.t)
m, a, P, D = p.m, p.a, p.P, p.D
ARMS = list(p.t.ARMS)
PRIMARY = "target"
CONTROL = [*p.SIMPLE, "clinical", "measured", "compressed", "rotated"]
ALL = [PRIMARY, *CONTROL]
REPORT = [
    "comparisons",
    "per_drug",
    "errors",
    "learning",
    "omissions",
    "by_seed",
    "conditional",
    "added",
]
LOCK = P / "evaluation.json"


def truth(x):
    cols = ["trial", "y", "structure", "manual"]
    obs = x[cols].copy()
    obs["external"] = False
    if D == "osteo":
        new = a.read(m.HERE / "outside/graded.csv")
        if list(new.trial) != ["NCT00089674"] or set(new.trial) & set(obs.trial):
            raise ValueError("Wrong additional trial")
        obs = pd.concat(
            [
                obs,
                new[["trial", "y"]].assign(external=True, structure=False, manual=""),
            ],
            ignore_index=True,
        )
    return obs


def predictions(tables, x):
    b = tables["baselines"]
    individual = tables["individual"]
    if individual.duplicated(["trial", "arm", "seed", "step"]).any():
        raise ValueError("Duplicate draw result")
    obs = truth(x)
    if set(obs.trial) != set(b.trial) or set(individual.trial) != set(b.trial):
        raise ValueError("Clinical coverage")
    data = b.merge(obs, on="trial", validate="1:1")
    st = tables["structures"]
    if set(data[data.structure].trial) != set(st.trial):
        raise ValueError("Structure coverage")
    data = data.merge(st, on=m.ID, how="left", validate="1:1")
    if not data.structure_score.notna().equals(data.structure):
        raise ValueError("Missing scores")
    rows = tables["estimates"]
    order = list(data.trial)
    matrix = rows.pivot(index="trial", columns=["arm", "step"], values="mean").reindex(
        order
    )

    def join(arm, step):
        if (arm, step) not in matrix:
            return np.full(len(data), np.nan)
        return pd.to_numeric(matrix[arm, step], errors="coerce").to_numpy(float)

    for arm in ARMS:
        data[arm] = join(arm, p.FINAL)
    for seed in p.SEEDS:
        s = individual[individual.seed.eq(seed) & individual.step.eq(p.FINAL)]
        table = s.pivot(index="trial", columns="arm", values="value").reindex(
            index=order, columns=ARMS
        )
        for arm in ARMS:
            # Carry trial identity through the lookup. The output has a numeric index.
            data[f"{arm}_{seed}"] = pd.to_numeric(data.trial.map(table[arm]))
    for arm in ARMS:
        pair = data[[f"{arm}_{seed}" for seed in p.SEEDS]]
        np.testing.assert_allclose(
            pair.mean(axis=1, skipna=False),
            data[arm],
            rtol=2e-14,
            atol=1e-14,
            equal_nan=True,
        )
    data["new"] = data.covered & ~data.structure
    data["support"] = np.select(
        [data.external, data.new, data.covered & data.structure, data.structure],
        ["outside", "target only", "both", "structure only"],
        default="clinical only",
    )
    for key in ["covered", "structure", "external", "new", "beyond_x"]:
        if data[key].dtype != bool:
            raise ValueError("Incorrect subgroup flag")
    if len(data[~data.external]) != m.N[0] or sum(data.new & ~data.external) != m.N[3]:
        raise ValueError("Unexpected trial counts")
    for arm in ("measured", "compressed", "rotated", "target", "target_half"):
        w = data[~data.covered]
        np.testing.assert_array_equal(
            w[arm], w["clinical" + ("_half" if arm.endswith("_half") else "")]
        )
    return data, join


def loss(x, cols):
    v = x[cols].sub(x.y, axis=0).abs()
    return v.groupby(x.key).agg(lambda z: z.mean(skipna=False))


def metrics(x, cols):
    u = loss(x, cols)
    avg = u.mean(skipna=False)
    return {c: float(avg[c]) for c in cols}


def summary(name, x, cols):
    e = metrics(x, cols)
    return [
        {
            "panel": name,
            "method": col,
            "trials": len(x),
            "drugs": x.key.nunique(),
            "families": x.family.nunique(),
            "error": e[col],
        }
        for col in cols
    ]


def better(errors, margin=0.0):
    if not all(np.isfinite(errors[c]) for c in ALL):
        return False
    best = min(errors[c] for c in CONTROL)
    return bool(
        errors[PRIMARY] < (1 - margin) * best
        or (margin > 0 and errors[PRIMARY] == (1 - margin) * best and best > 0)
    )


def analysis(data, join, runs):
    x = data.loc[~data.external]
    primary = x[x.covered]
    new = x[x.new]
    direct = primary[primary.manual.eq("")]
    both = primary[primary.structure]
    panels = {
        "target": primary,
        "added": new,
        "both": both,
        "no_manual": direct,
        "all": x,
        "structure": x[x.structure],
    }
    if len(data) > len(x):
        panels["outside"] = data[data.external]
    if len(x[~x.covered]):
        panels["missing"] = x[~x.covered]
    summary_rows = []
    for name, z in panels.items():
        methods = ALL + p.COMPARE if name in ("structure", "both") else ALL
        summary_rows.extend(summary(name, z, methods))
    by_family = []
    for fam in sorted(set(primary.family)):
        sub = primary.loc[primary.family.ne(fam)]
        e = metrics(sub, ALL)
        by_family.append(
            dict(omitted=fam, drugs=sub.key.nunique(), better=better(e), **e)
        )
    by_seed = []
    for seed in p.SEEDS:
        v = primary.copy()
        for arm in ARMS:
            v[arm] = v[f"{arm}_{seed}"]
        e = metrics(v, ALL)
        by_seed.append(dict(seed=seed, better=better(e), **e))
    learning = []
    for step in p.f.STEPS:
        for arm in ARMS:
            trial = data.copy()
            trial[arm] = join(arm, step)
            for name in ("target", "added"):
                z = trial.loc[panels[name].index]
                learning.append(dict(step=step, **summary(name, z, [arm])[0]))
    errors = metrics(primary, ALL)
    previous = metrics(both, [PRIMARY, *p.COMPARE])
    cond = [
        ("complete", runs.status.eq("ok").all() and not runs.fallback.any()),
        ("ten_percent", better(errors, 0.10)),
        ("each_seed", all(r["better"] for r in by_seed)),
        ("omissions", all(r["better"] for r in by_family)),
        ("new_drugs", better(metrics(new, ALL))),
        ("without_manual", better(metrics(direct, ALL))),
    ]
    gates = pd.DataFrame(cond, columns=["test", "passed"])
    per = x.groupby("key").agg(
        drug=("drug", "first"),
        family=("family", "first"),
        trials=("trial", "size"),
        support=("support", "first"),
    )
    per = per.join(loss(x, [*ALL, *p.COMPARE])).reset_index()
    top = min(CONTROL, key=lambda c: errors[c] if np.isfinite(errors[c]) else np.inf)
    per["primary_control"] = top
    per["closer"] = per.target.lt(per[top])
    per.loc[per.support.isin(["structure only", "clinical only"]), "closer"] = False
    record = {
        "disease": D,
        "comparisons": len(x),
        "drugs": x.key.nunique(),
        "families": x.family.nunique(),
        "covered": len(primary),
        "scored_drugs": primary.key.nunique(),
        "target_families": primary.family.nunique(),
        "new": len(new),
        "new_drugs": new.key.nunique(),
        "shared": len(both),
        "union": int((x.covered | x.structure).sum()),
        "union_drugs": x[x.covered | x.structure].key.nunique(),
        "closest": top,
        "closer": int(per.closer.sum()),
        "overlap_closer": bool(previous[PRIMARY] < min(previous[k] for k in p.COMPARE)),
        "primary_complete": bool(
            runs.loc[runs.arm.eq(PRIMARY), "status"].eq("ok").all()
            and not runs.loc[runs.arm.eq(PRIMARY), "fallback"].any()
        ),
        "fallback_runs": int(runs.fallback.sum()),
        "advance": bool(gates.passed.all()),
    }
    return [
        data,
        per,
        pd.DataFrame(summary_rows),
        pd.DataFrame(learning),
        pd.DataFrame(by_family),
        pd.DataFrame(by_seed),
        gates,
        new,
    ], record


def freeze(files, record):
    return {
        "summary": record,
        "files": {
            str(k.relative_to(m.HERE)): m.s.digest(k)
            for k in [Path(__file__), p.LOCK, m.LOCK, *files]
        },
    }


def run(check):
    tables = p.frozen()
    x = m.freeze()
    data, join = predictions(tables, x)
    results, record = analysis(data, join, tables["runs"])
    files = [P / (name + ".csv") for name in REPORT]
    for file, r in zip(files, results, strict=True):
        a.publish(file, r, check)
    a.publish(LOCK, freeze(files, record), check)
    print(record)
    print(
        results[2]
        .query("panel == 'target'")[["method", "error"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
