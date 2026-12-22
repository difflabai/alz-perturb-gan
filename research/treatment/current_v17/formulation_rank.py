"""Keep the original molecules fixed while swapping one tissue profile at a time."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import formulation_infer as i
    import second_gene_rank as r
require_local(i, r, r.daily)
D, HERE, P, read, publish, stamp = i.D, i.HERE, i.P, i.read, i.publish, i.stamp
TRIAL = i.DAILY
BP = i.BP
K = {"copd": 4, "osteo": 2, "alz": 4}[D]
FOCUS = {"copd": "CHEMBL1201335", "osteo": "CHEMBL924", "alz": "CHEMBL659"}[D]
PRIOR = ("chlorthalidone" if D == "osteo" else "losartan", "lisinopril")
ARMS = {
    "old": (False, False),
    "score_only": (False, True),
    "prompt_only": (True, False),
    "new": (True, True),
}
DECODERS = ("balanced", "uncached", "adjusted")
REF = ("direct", "projected")
LOCK = P / "rank.json"
OUT = ("ranks", "choices")
EPS = 1e-12


def original(source, kind, x):
    if source == TRIAL:
        labels, genes, raw = i.f.frozen()
        tissue = genes.set_index("gene", verify_integrity=True)[list(i.STATES[1:])]
        ids = ["blank", *x.key]
        past = i.f.P
    elif source == BP:
        with local_imports():
            import blood_pressure_infer as bp
        require_local(bp, bp.panel)
        panel, tissues, vals = bp.frozen()
        label = kind if D == "osteo" else D
        labels = ["blank", *panel.key]
        tissue = tissues[label]
        raw = vals[label]
        subset = panel.set_index("key", verify_integrity=True).loc[
            x.key + "_1000_named"
        ]
        if (
            not subset.parent.tolist() == x.key.tolist()
            or not subset.name.tolist() == x.name.tolist()
            or not subset.smiles.tolist() == x.smiles.tolist()
        ):
            raise ValueError("Changed molecule")
        ids = ["blank", *subset.index]
        past = bp.P
    else:
        raise ValueError(source)
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate prompt keys")
    old = read(past / "diagnostics.csv")
    if source == BP:
        old = old[old.tissue == label]
    before = (
        old.loc[old.state == "generated"]
        .set_index("key", verify_integrity=True)
        .loc[ids, "prompt_hash"]
    )
    req = read(P / "prompts.csv")
    q = req[(req.panel == source) & (req.tissue == kind)]
    if q.prior.tolist() != list(before) or q.key.tolist() != ["blank", *x.key]:
        raise ValueError("Different v21 question")
    pd.testing.assert_frame_equal(
        tissue, i.values(source, kind, False), check_exact=True, check_dtype=False
    )
    return {s: raw[s][[labels.index(k) for k in ids]] for s in i.STATES}


def crossed(keys, left, right, old, fresh):
    if not left.index.is_unique or not left.index.equals(right.index):
        raise ValueError("Gene order")
    pd.testing.assert_frame_equal(left[list(REF)], right[list(REF)], check_exact=True)
    out = {}
    for name, (call, profile) in ARMS.items():
        result = r.scores(
            keys,
            right if profile else left,
            {**old, "generated": fresh if call else old["generated"]},
        )
        if list(result.parent) != keys[1:]:
            raise ValueError("Molecule order")
        for method in DECODERS:
            out[name, method] = result[method + "_generated"].to_numpy()
            for control in REF:
                z = result[method + "_" + control].to_numpy()
                np.testing.assert_array_equal(z, out.setdefault((control, method), z))
    if not all(
        np.isfinite(v).all() and np.all(abs(v) <= 1 + EPS) for v in out.values()
    ):
        raise ValueError("Invalid scores")
    return out


def combine(parts):
    if tuple(parts) == ("formation", "breakdown"):
        a, b = parts.values()
        if set(a) != set(b) or any(a[n].shape != b[n].shape for n in a):
            raise ValueError("Incomplete pairing")
        return {n: (b[n] - a[n]) / 2 for n in a}
    if len(parts) != 1 or "formation" in parts or "breakdown" in parts:
        raise ValueError("Missing arm")
    return next(iter(parts.values()))


def values(source, v):
    x = i.panel(source)
    parts = {}
    for group, t in i.TABLES:
        if group != source:
            continue
        previous = original(group, t, x)
        parts[t] = crossed(
            ["blank", *x.key],
            i.values(group, t, False),
            i.values(group, t, True),
            previous,
            v[group, t],
        )
    return x, combine(parts)


def control(source, x, current):
    if source == TRIAL:
        historic = read(i.f.P / "ranks.csv")
        historic = historic.loc[historic.panel == "daily"]
        df = historic.pivot(index="parent", columns="method", values="score").loc[x.key]
    else:
        old = read(HERE / "blood_pressure/scores.csv")
        old = old[(old.level == 1000) & (old.tag == "named")]
        df = old.pivot(index="drug", columns=["profile", "method"], values="score").loc[
            list(i.SIX)
        ]
    for (arm, method), val in current.items():
        if arm not in ("old", *REF):
            continue
        profile = "generated" if arm == "old" else arm
        column = method + "_" + profile if source == TRIAL else (profile, method)
        np.testing.assert_allclose(val, df[column].to_numpy(), atol=EPS, rtol=0)


def ordered(x, scores):
    base = read(HERE / "rank_transfer/features.csv")
    rows = base.loc[base.disease == D].set_index("parent", verify_integrity=True)
    if set(rows.index) != set(x.key) or FOCUS not in rows.index:
        raise ValueError("Changed panel")
    t = (
        rows.loc[x.key, ["name", "enrolled", "family", "trial"]]
        .reset_index()
        .rename(columns={"key": "parent", "name": "drug"})
    )
    if not (t.enrolled > 0).all() or t.trial.duplicated().any():
        raise ValueError("Invalid size control")
    result = []
    for (arm, method), v in {**scores, ("size", "enrolled"): t.enrolled.values}.items():
        g = t.assign(score=v, arm=arm, method=method)
        ranked = r.daily.ranking(g, "score")
        g = g.set_index("parent", verify_integrity=True).loc[ranked].reset_index()
        g["rank"] = np.arange(len(g)) + 1
        g["selected"] = g["rank"] <= K
        result.append(g)
    return pd.concat(result, ignore_index=True)


def choices(x, scores):
    names = x.name.str.removesuffix(" anhydrous").tolist()
    if tuple(names) != i.SIX:
        raise ValueError("Changed pairs")
    for (arm, method), v in scores.items():
        data = dict(zip(names, v, strict=True))
        for a, b in itertools.combinations(names, 2):
            diff = data[a] - data[b]
            if not np.isfinite(diff):
                raise ValueError("Nonfinite comparison")
            pick = "tie" if abs(diff) <= EPS else a if diff > 0 else b
            yield {
                "first": a,
                "second": b,
                "primary": {a, b} == set(PRIOR),
                "arm": arm,
                "method": method,
                "first_score": data[a],
                "second_score": data[b],
                "pick": pick,
            }


def proof():
    files = [
        Path(__file__),
        i.LOCK,
        HERE / "blood_pressure/rank.json",
        HERE / "second_gene_rank.py",
        HERE / "second_gene/ranks.csv",
        HERE / "rank_transfer/features.csv",
        HERE / "everyday_rank.py",
        *(P / (k + ".csv") for k in OUT),
    ]
    return {"project": D, "inputs": {str(p.relative_to(HERE)): stamp(p) for p in files}}


def frozen():
    if json.loads(LOCK.read_text()) != proof():
        raise ValueError("Changed ranks")
    return {k: read(P / (k + ".csv")) for k in OUT}


def run(check):
    v = i.frozen()
    for source in (TRIAL, BP):
        x, scores = values(source, v)
        control(source, x, scores)
        if source == TRIAL:
            publish(P / "ranks.csv", ordered(x, scores), check)
        else:
            publish(P / "choices.csv", pd.DataFrame(choices(x, scores)), check)
    publish(LOCK, proof(), check)
    print(D, {key: len(df) for key, df in frozen().items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
