"""Verify every saved draw, freeze blind predictions, and compare matched regressions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import molecule_predict as p
    import target_fit as t
require_local(t, p)
m, a, s, f, D, P, HERE = t.m, t.a, t.s, t.f, t.D, t.P, t.HERE
if D == "osteo":
    with local_imports():
        import target_hip as bridge
    require_local(bridge)
    EXTRA = [bridge.P / "predictions.json", HERE / "outside/graded.csv"]
else:
    with local_imports():
        import formulation_rank as bridge
    require_local(bridge)
    EXTRA = [bridge.LOCK]

SEEDS = a.SEEDS
FINAL = f.STEPS[-1]
SIMPLE = [
    "zero",
    "origin",
    "nearby",
    "line_generated",
    "line_direct",
    "line_projected",
    *(["identity"] if D == "alz" else []),
]
COMPARE = ["structure_line", "structure_origin"]
LOCK = P / "predictions.json"
FILES = ["baselines", "individual", "runs", "estimates", "history", "structures"]


def structure(x):
    if D == "osteo":
        z = bridge.scores()[["key", "structure_score"]]
    else:
        z = bridge.frozen()["ranks"]
        z = z.loc[z.arm.eq("new") & z.method.eq("balanced"), ["parent", "score"]].copy()
        z.columns = ["key", "structure_score"]
    if not z.key.is_unique or not np.isfinite(z.structure_score).all():
        raise ValueError("Bad structure score")
    out = x[x.structure].merge(z, on="key", validate="m:1", how="left")
    if out.structure_score.isna().any() or len(out) != m.N[2]:
        raise ValueError("Missing structure score")
    return out


def extend(held, fold):
    if D != "osteo" or "denosumab" not in set(held.key):
        return held
    # This query is additional. Never add it to the training or internal evaluation panels.
    outside = pd.read_csv(
        EXTRA[1], usecols=["trial", "key", "x"], float_precision="round_trip"
    )
    if list(outside.trial) != ["NCT00089674"] or list(outside.key) != ["denosumab"]:
        raise ValueError("Outside panel changed")
    row = held.loc[held.key.eq("denosumab")].copy()
    if len(row) != 1 or not row.fold.eq(fold).all():
        raise ValueError("Wrong group")
    row[["trial", "x"]] = outside[["trial", "x"]].to_numpy().tolist()
    return pd.concat([held, row], ignore_index=True)


def line(data, z=None):
    if z is None:
        z, w = data["z"], data["w"]
    else:
        if z.shape != (a.N, len(data["sd"])) or not np.isfinite(z).all():
            raise ValueError("Wrong draw")
        w = np.full(a.N, 1 / a.N)
    X = z[:, :-1]
    L = (X.T * w) @ X
    if L.shape == (2, 2):
        L[1, 1] += 1.0
    beta = np.linalg.solve(L, (X.T * w) @ z[:, -1])
    coef = beta * data["sd"][-1] / data["sd"][:-1]
    pred = (data["query"] @ beta) * data["sd"][-1]
    if not np.isfinite(pred).all():
        raise ValueError("Invalid prediction")
    return pred, coef


def baseline(x, st):
    rows = []
    shared = []
    for k in range(m.K):
        train, held = m.split(x, k)
        held = extend(held, k)
        z = held[m.ID + ["x", "covered"]].copy()
        z["zero"] = 0.0
        data = t.encode(train, held, None)
        z["origin"] = line(data)[0]
        z["nearby"] = p.estimate(data, drugs=train.key.nunique()).pred.to_numpy()
        z["beyond_x"] = held.x.abs().gt(train.x.abs().max())
        if D == "alz":
            z["identity"] = held.x
        for col in m.INPUTS:
            data = t.encode(train, held, col)
            z["line_" + col] = np.where(held.covered, line(data)[0], z.origin)
        rows.append(z)
        tr = st[st.fold.ne(k)]
        ho = st[st.fold.eq(k)].drop(columns=["y"])
        if len(ho):
            v = ho[m.ID + ["structure_score"]].copy()
            v["structure_line"] = line(t.encode(tr, ho, "structure_score"))[0]
            v["structure_origin"] = line(t.encode(tr, ho, None))[0]
            shared.append(v)
    out = pd.concat(rows, ignore_index=True)
    v = pd.concat(shared, ignore_index=True)
    if not out.trial.is_unique or not v.trial.is_unique or len(v) != m.N[2]:
        raise ValueError("Bad baseline")
    return out, v


def check_one(root, x, arm, k, seed):
    train, held, data = t.inputs(x, arm, k)
    meta = t.receipt(train, data, arm, k, seed)
    held = extend(held, k)
    data = t.encode(train, held, t.ARMS[arm], arm == "rotated")
    file = root / f.tag(arm, k, seed)
    r = json.loads(file.read_text())
    stop = r.get("failed_at", FINAL + 1)
    if type(stop) is not int or not 0 <= stop <= FINAL + 1:
        raise ValueError("Invalid step")
    if stop <= FINAL:
        if r["status"] not in ("LinAlgError", "_LinAlgError", "FloatingPointError"):
            raise ValueError("Failure type")
        meta.update(status=r["status"], failed_at=stop)
    else:
        meta.update(status="ok")
    meta.update(records=r["records"])
    if meta != r or [v["step"] for v in r["records"]] != [
        i for i in f.STEPS if i < stop
    ]:
        raise ValueError("Changed training receipt")
    base = {"arm": arm, "fold": k, "seed": seed}
    run = {
        **base,
        "status": r["status"],
        "failed_at": r.get("failed_at", ""),
        "drugs": len(r["keys"]),
        "scored": r["scored"],
        "fallback": r["fallback"],
        "trials": len(train),
        "training": "|".join(r["train"]),
        "receipt": s.digest(file),
        "matrix": r["inputs"],
        "weights": r["weights"],
        "center": r["center"],
    }
    records = []
    pred = []
    for row in r["records"]:
        i = row["step"]
        if (
            set(row) != {"step", "draws", "params"}
            or s.digest(root / f.tag(arm, k, seed, i)) != row["params"]
        ):
            raise ValueError("Changed generator")
        z = p.replay(root, arm, k, seed, row, len(data["sd"]))
        y, b = line(data, z)
        records.append(
            {**base, **row, "slope": b[0], "modifier": b[1] if len(b) > 1 else 0.0}
        )
        pred.append(held[m.ID + ["covered"]].assign(arm=arm, seed=seed, step=i, raw=y))
    return run, records, pred


def policy(v):
    keys = [*m.ID, "seed", "step"]
    if v.duplicated([*keys, "arm"]).any() or set(v.arm) - set(t.ARMS):
        raise ValueError("Invalid records")
    v = v.copy()
    v["source"] = np.where(v.arm.str.endswith("_half"), "clinical_half", "clinical")
    clinical = v.loc[v.arm.eq(v.source), keys + ["source", "raw"]].rename(
        columns={"raw": "fallback"}
    )
    out = v.merge(clinical, on=keys + ["source"], how="left", validate="m:1")
    out["value"] = np.where(out.covered, out.raw, out.fallback)
    return out.drop(columns=["source", "fallback"])


def combine(v):
    groups = v.groupby([*m.ID, "arm", "step"], sort=False).value
    out = groups.agg(["count", "mean", "min", "max"]).reset_index()
    if (out["count"] > len(SEEDS)).any() or set(v.seed) - set(SEEDS):
        raise ValueError("Invalid seeds")
    out.loc[out["count"].ne(len(SEEDS)), "mean"] = np.nan
    return out


def stamp():
    return {
        str(q.relative_to(HERE)): s.digest(q)
        for q in [
            *t.FILES,
            Path(__file__),
            HERE / "molecule_predict.py",
            *EXTRA,
            *(P / (k + ".csv") for k in FILES),
        ]
        if q.is_relative_to(HERE)
    } | {
        "wheel": a.release.WHEEL_SHA256,
        "config": s.digest(HERE.parent / "formulation.active.json"),
    }


def frozen():
    a.publish(LOCK, stamp(), True)
    return {k: a.read(P / (k + ".csv")) for k in FILES}


def run(root, check):
    x = m.freeze()
    st = structure(x)
    b, shared = baseline(x, st)
    runs = []
    records = []
    frames = []
    for job in t.JOBS:
        r, rs, ps = check_one(root, x, *job)
        runs.append(r)
        records.extend(rs)
        frames.extend(ps)
    v = policy(pd.concat(frames, ignore_index=True))
    combined = combine(v)
    for k, z in zip(
        FILES,
        [b, v, pd.DataFrame(runs), combined, pd.DataFrame(records), shared],
        strict=True,
    ):
        if "y" in z:
            raise ValueError("Held response in forecast file")
        a.publish(P / (k + ".csv"), z, check)
    a.publish(LOCK, stamp(), check)
    frozen()
    print(
        D,
        len(runs),
        "runs",
        len(records),
        "verified draw sets",
        len(b),
        "forecasts",
        len(shared),
        "structures",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wheel", type=Path, required=True)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--probe", action="store_true")
    args = cli.parse_args()
    f.setup()
    a.release.audit(args.wheel)
    if args.probe:
        x = m.freeze()
        print(D, [len(v) for v in baseline(x, structure(x))])
        if args.root:
            r, v, g = check_one(args.root, x, *t.JOBS[0])
            print(r["status"], len(v), len(g))
    elif args.root:
        run(args.root, args.check)
    else:
        cli.error("Provide --root")
