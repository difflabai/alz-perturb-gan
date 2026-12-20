"""Train the paired model and all controls with the same whole-family exclusions."""

import argparse
import gzip
import hashlib
import json

import numpy as np
import pandas as pd

import controller_fit as c
import paired_check
import paired_model as pg
from controller_fit import m, s

D = s.D
ROOT = s.HERE / "paired"
ROUND = s.ROOT.parent / "rounds/2026-12-20-paired"
GOOD_ROUND = s.ROOT.parent / "rounds/2026-12-20-paired-signals"
SOURCE = {
    "copd": ["donor1", "donor2a"],
    "osteo": ["mts0", "mts14"],
    "alz": ["worst_viability", "worst_tau"],
}
MAIN = "ParticleGAN E22"
RIDGE = "Ridge"
FULL = "Ridge with guard"
ZERO = "Mean"
BARE = "Standalone E22"
SQUARE = "Squared error"
NOGEN = "No generated state"
NOCELL = "No CellGemma"
HIDE = {NOGEN: m.CELL[-2:], NOCELL: m.CELL}
AUX = [*HIDE]
METADATA = ["key", "fold", "fraction"]
PRIOR = "ParticleGAN v21 search"
LAB = "Lab average"
ONE = "Single ridge"
UNIT = 5
PLAN = {
    "osteo": "4f6bdf8314ca4a09173ddfca1dd6922d1da424de",
    "copd": "ff2e2918845358dca20229649517494a086f0c5d",
    "alz": "d0f5c457d1ab9a0e8e178b31cbb134279d6b375d",
}[D]


def recipe(f):
    return [MAIN, BARE, *AUX] if f == 1 else [MAIN, BARE]


def yraw(t):
    a = s.table(s.WIDE / "outcomes.csv").set_index("key", verify_integrity=True)
    x = a.loc[t.key, SOURCE[D]].to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("Incomplete targets")
    return x


def activity(values):
    return values[:, 0] if D == "alz" else values.min(1)


def rank(training, query):
    """Coordinatewise training empirical mid-CDF. No scaling on receiving drugs."""
    if (
        training.shape[1] != 2
        or query.shape[1] != 2
        or not len(training)
        or not np.isfinite(np.vstack([training, query])).all()
    ):
        raise ValueError("Invalid outcomes")
    return m.midrank(training, query)


def masks(study, k, f):
    pool, te = study.split(k, f)
    count = 0
    guard = np.zeros(len(pool), bool)
    for j in sorted(set(study.group[pool])):
        use = study.group[pool] == j
        order = np.unique(study.order[pool][use])
        n = min(int(np.ceil(len(order) / 8)), max(0, len(order) - 2))
        if n:
            guard |= use & (study.order[pool] >= order[-n])
        count += n
    train = pool[~guard]
    g = pool[guard]
    sets = [set(study.family[i]) for i in [train, g, te]]
    if (
        not count
        or count != len(sets[1])
        or sum(map(len, sets)) != len(set.union(*sets))
    ):
        raise ValueError("Family overlap or missing guard")
    return train, g, te, pool


def build(study, tr, query, two, omit=()):
    if len(tr) != len(two) or len(set(omit) - set(m.FEATURES)):
        raise ValueError("Unexpected rows")
    warning = -activity(two)
    x, z = c.data(study, tr, warning, query)
    keep = ~np.isin(m.FEATURES, list(omit))
    x = x[:, keep]
    z = z[:, keep]
    target = rank(two, two)
    preds = m.linear(x, target, np.vstack([x, z]))
    return x, z, target, preds


def input_matrix(design, source):
    x, z, target, pred = design
    base = np.zeros_like(pred) if source == BARE else pred
    return np.column_stack((np.vstack([x, z]), base)), target


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


def file(k, f, name, seed):
    return (
        ROOT / "runs" / (f"{k}-{int(f * 100)}-{name.replace(' ', '-')}-{seed}.json.gz")
    )


def train(ex, k, f, name, seed, inputs, refit, check):
    x, t, g, h, q = inputs
    path = file(k, f, name, seed)
    params = {
        "plan": PLAN,
        "model": s.stamp(s.HERE / "paired_model.py"),
        "release": pg.VERSION,
        "example": pg.SHA,
        "fold": k,
        "fraction": f,
        "arm": name,
        "seed": seed,
        "inputs": [digest(a) for a in inputs],
    }
    fresh = refit and (check or not path.exists())
    if fresh:
        records = (
            pg.square(x, t, q, seed)
            if name == SQUARE
            else pg.run(ex, x, t, g, h, q, seed)
        )
        s.save(path, {"params": params, "records": records}, check)
    log = json.loads(gzip.decompress(path.read_bytes()))
    if log["params"] != params or [r["steps"] for r in log["records"]] != list(
        pg.STEPS
    ):
        raise ValueError("Incompatible run")
    return log["records"]


def extra(pred, thresholds):
    if D == "copd":
        return pred.min(1)
    if D == "alz":
        return np.minimum(pred[:, 0] - thresholds[0], thresholds[1] - pred[:, 1])
    raise ValueError("No secondary task")


def run_one(t, study, old, values, k, f, ex, refit, check):
    tr, g, te, pool = masks(study, k, f)
    train_y = values[tr]
    guard_y = rank(train_y, values[g])
    take = np.r_[g, te]
    mask_cut = rank(train_y, np.array([[-1.0, -2.0]]))[0]
    base = build(study, tr, take, train_y)
    x, z, v, pred = base
    n = len(te)
    if D == "alz":
        np.testing.assert_array_equal(-activity(train_y), -train_y[:, 0])
    inc = build(study, pool, te, values[pool])
    all_methods = {ZERO: np.zeros((n, 2)), RIDGE: pred[-n:], FULL: inc[-1][-n:]}
    audit = []
    for arm in recipe(f) + [SQUARE]:
        design = build(study, tr, take, train_y, HIDE[arm]) if arm in HIDE else base
        a, y = input_matrix(design, arm)
        batch = (a[: len(tr)], y, a[len(tr) : -n], guard_y, a[-n:])
        if len(batch[2]) != len(g):
            raise ValueError("Split changed")
        steps = []
        for seed in pg.SEEDS:
            draws = train(ex, k, f, arm, seed, batch, refit, check)
            for row in draws:
                v = np.asarray(row["values"])
                if v.shape != (n, 2) or not np.isfinite(v).all():
                    raise ValueError("Model output")
                audit.append(
                    dict(
                        fold=k,
                        fraction=f,
                        method=arm,
                        fit=len(tr),
                        guard=len(g),
                        held=n,
                        **{u: b for u, b in row.items() if u != "values"},
                    )
                )
            steps.append(np.stack([np.asarray(r["values"]) for r in draws]))
            all_methods[arm + " " + str(seed)] = steps[-1][-1]
        mean = np.mean(steps, axis=0)
        all_methods[arm + " at 100"] = mean[0]
        all_methods[arm] = mean[-1]
    a = (
        old[(old.fold == k) & (old.fraction == f)]
        .set_index("key", verify_integrity=True)
        .loc[t.key.iloc[te]]
    )
    prev = a[c.MAIN].to_numpy()
    risk = {name: -activity(estimate) for name, estimate in all_methods.items()}
    risk[ONE] = m.linear(x, c.pct(-activity(train_y)), z[-n:])
    risk[LAB] = z[-n:, 2:8].mean(1)
    risk[PRIOR] = prev
    risk["Full single ridge"] = m.linear(inc[0], c.pct(-activity(values[pool])), inc[1])
    risk["Full lab average"] = inc[1][:, 2:8].mean(1)
    for j, name in enumerate(m.FEATURES):
        risk["Input " + name] = z[-n:, j]
    signal = {}
    if D != "osteo":
        signal = {
            name: extra(
                estimate,
                mask_cut
                if name != FULL
                else rank(values[pool], np.array([[-1.0, -2.0]]))[0],
            )
            for name, estimate in all_methods.items()
        }
        signal.update({ONE: -risk[ONE], LAB: -risk[LAB], PRIOR: -risk[PRIOR]})

    def table(scores):
        u = pd.DataFrame(scores, index=range(n))
        if not np.isfinite(u.to_numpy()).all():
            raise ValueError("Missing values")
        return u.assign(key=t.key.iloc[te].tolist(), fold=k, fraction=f)

    record = []
    for name, v in all_methods.items():
        record.append(
            pd.DataFrame(
                {
                    "key": t.key.iloc[te].tolist(),
                    "method": name,
                    "fold": k,
                    "fraction": f,
                    "a": v[:, 0],
                    "b": v[:, 1],
                }
            )
        )
    sets = pd.DataFrame(
        {"key": t.key, "family": t.family, "fold": k, "fraction": f, "role": "absent"}
    )
    for j, lab in [(tr, "fit"), (g, "guard"), (te, "test")]:
        sets.loc[j, "role"] = lab
    print(D, k, f, len(tr), len(g), len(te), len(audit), flush=True)
    return (
        table(risk),
        table(signal),
        pd.concat(record, ignore_index=True),
        pd.DataFrame(audit),
        sets,
    )


def rules(z):
    return [key for key in z if key not in METADATA and not z[key].isna().all()]


def board(t, z):
    names = t.set_index("key").name
    rows = []
    for f, part in z.groupby("fraction"):
        if not part.key.is_unique or set(part.key) != set(t.key):
            raise ValueError("Incomplete panel")
        for rule in rules(part):
            if not np.isfinite(part[rule]).all():
                raise ValueError("Incomplete fold")
            q = (
                part.sort_values(["fold", rule, "key"], ascending=[True, False, True])
                .groupby("fold")
                .head(UNIT)
            )
            if len(q) != 20:
                raise ValueError("Budget")
            rows.append(
                pd.DataFrame(
                    {
                        "key": q.key,
                        "id": q.key.map(names) + " (" + q.key + ")",
                        "fold": q.fold,
                        "rank": q.groupby("fold").cumcount() + 1,
                        "rule": rule,
                        "fraction": f,
                        "score": q[rule],
                    }
                )
            )
    a = pd.concat(rows, ignore_index=True)
    return a, {
        name: group.id.tolist() for name, group in a[a.fraction == 1].groupby("rule")
    }


def studies():
    yield "warnings", ROUND, "Low cell activity"
    if D != "osteo":
        yield (
            "signals",
            GOOD_ROUND,
            {
                "copd": "Higher airway growth in two donors",
                "alz": "Lower tau ratio and preserved ATP",
            }[D],
        )


def receipt():
    files = [
        file(k, f, a, seed)
        for k in range(4)
        for f in m.FRACTIONS
        for a in recipe(f) + [SQUARE]
        for seed in pg.SEEDS
    ]
    if set(files) != set((ROOT / "runs").glob("*.json.gz")):
        raise ValueError("Training files")
    files.extend(
        s.HERE / p
        for p in [
            "paired_model.py",
            "paired_fit.py",
            "paired_check.py",
            "PAIRED_PLAN.md",
            "controller_fit.py",
            "warning_model.py",
            "controllers/lock.json",
            "warnings/inputs.json",
            "paired/synthetic.json",
        ]
    )
    for key, folder, _ in studies():
        files.extend(
            [
                ROOT / (key + ".csv.gz"),
                ROOT / (key + "_picks.csv.gz"),
                folder / "picks.json",
                folder / "round.json",
            ]
        )
    files.extend(
        [ROOT / "vectors.csv.gz", ROOT / "training.csv", ROOT / "samples.csv.gz"]
    )
    return {str(p.relative_to(s.ROOT.parent)): s.stamp(p) for p in files}


def frozen():
    if json.loads((ROOT / "lock.json").read_text()) != receipt():
        raise ValueError("Files changed")
    return s.frozen()


def run(groups, refit, check):
    t, old, _ = c.frozen()
    pg.configure()
    paired_check.gate(json.loads((ROOT / "synthetic.json").read_text()))
    ex = pg.examples()
    design = c.fit.study(t)
    y = yraw(t)
    parts = [
        run_one(t, design, old, y, k, f, ex, refit, check)
        for f in m.FRACTIONS
        for k in groups or range(4)
    ]
    if groups:
        return
    risk, signal, record, train, split = [
        pd.concat(col, ignore_index=True) for col in zip(*parts, strict=True)
    ]
    for (key, folder, title), frame in zip(studies(), [risk, signal], strict=False):
        a, p = board(t, frame)
        info = {
            "title": title + " · paired ParticleGAN",
            "source": "research/treatment/current_v17/PAIRED_PLAN.md",
            "design": "Predict two lab measurements. Hold out chemical families and select five per group.",
            "endpoint": title + " in the earlier screen. No patient outcomes.",
        }
        for dest, u in [
            (ROOT / (key + ".csv.gz"), frame),
            (ROOT / (key + "_picks.csv.gz"), a),
            (folder / "round.json", info),
            (folder / "picks.json", p),
        ]:
            s.save(dest, u, check)
    for name, data in [
        ("vectors.csv.gz", record),
        ("training.csv", train),
        ("samples.csv.gz", split),
    ]:
        s.save(ROOT / name, data, check)
    s.save(ROOT / "lock.json", receipt(), check)
    frozen()
    print(len(train), "checkpoints", len(record), "vectors", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--groups", type=int, nargs="+", choices=range(4))
    p.add_argument("--refit", action="store_true")
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
