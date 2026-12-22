"""Rank the fixed compounds and all 15 pairs without consulting adverse event counts."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import diabetes_arms as a
    import diabetes_infer as i
    import formulation_rank as r
require_local(i, a, r, r.r)
P, HERE, D, publish, read, stamp = i.P, i.HERE, i.D, i.publish, i.read, i.stamp
LOCK = P / "rank.json"
OUT = ("scores", "choices")
BASIC = ("new", "old", "direct", "projected", "always SGLT2", "always DPP4")
CLASS = ("SGLT2", "DPP4")
PAIRS = tuple(itertools.product(i.SGLT, i.DPP))
DRUGS = i.SGLT + i.DPP


def compare(x, data):
    ref = i.prior.frozen()[0].set_index("parent").loc[x.key]
    if list(ref.drug) != list(DRUGS):
        raise ValueError("Drug order")
    if set(data) != set(itertools.product((*r.ARMS, *r.REF), r.DECODERS)):
        raise ValueError("Missing comparator")
    for (arm, method), values in data.items():
        if arm not in ("old", *r.REF):
            continue
        control = method + "_" + ("generated" if arm == "old" else arm)
        np.testing.assert_allclose(
            ref[control].astype(float), values, atol=r.EPS, rtol=0
        )


def preferences(values):
    if len(values) != len(DRUGS) or not np.isfinite(values).all():
        raise ValueError("Incomplete drug panel")
    weight = dict(zip(DRUGS, values, strict=True))
    for name, drugs in zip(CLASS, (i.SGLT, i.DPP), strict=True):
        weight[name] = np.mean([weight[d] for d in drugs])
    for first, second in (*PAIRS, CLASS):
        u, v = weight[first], weight[second]
        choice = "tie" if abs(u - v) <= r.EPS else first if u > v else second
        yield {
            "first": first,
            "second": second,
            "primary": (first, second) == i.PRIMARY,
            "first_score": u,
            "second_score": v,
            "margin": u - v,
            "preferred": choice,
        }


def output(x, data, arms):
    seen = arms.groupby(["first", "second"]).size().to_dict()
    if not set(seen) <= set(PAIRS):
        raise ValueError("Unrecognized label pair")
    seen[CLASS] = len(arms)
    choices = []
    scores = []
    for (arm, method), v in data.items():
        frame = pd.DataFrame(
            {
                "drug": DRUGS,
                "parent": list(x.key),
                "arm": arm,
                "method": method,
                "score": v,
            }
        )
        frame["rank"] = frame.score.rank(ascending=False, method="min").astype(int)
        scores.append(frame.sort_values(["rank", "drug"]))
        for q in preferences(v):
            choices.append(
                dict(
                    arm=arm,
                    method=method,
                    trials=seen.get((q["first"], q["second"]), 0),
                    **q,
                )
            )
    for name, j in zip(BASIC[-2:], (0, 1), strict=True):
        for pair in (*PAIRS, CLASS):
            choices.append(
                {
                    "arm": name,
                    "method": "balanced",
                    "trials": seen.get(pair, 0),
                    "first": pair[0],
                    "second": pair[1],
                    "primary": pair == i.PRIMARY,
                    "preferred": pair[j],
                }
            )
    return pd.concat(scores, ignore_index=True), pd.DataFrame(choices)


def proof():
    files = [
        i.LOCK,
        a.LOCK,
        Path(__file__),
        HERE / "formulation_rank.py",
        HERE / "second_gene_rank.py",
        HERE / "everyday_rank.py",
        i.extra.P / "scores.csv",
        *(P / (key + ".csv") for key in OUT),
    ]
    return {"project": D, "files": {str(f.relative_to(HERE)): stamp(f) for f in files}}


def frozen():
    if json.loads(LOCK.read_bytes()) != proof():
        raise ValueError("Different ranking")
    return {key: read(P / (key + ".csv")) for key in OUT}


def run(check):
    x, left, right, raw, new = i.frozen()
    data = r.crossed(["blank", *x.key], left, right, raw, new)
    compare(x, data)
    for out, df in zip(OUT, output(x, data, a.frozen()), strict=True):
        publish(P / (out + ".csv"), df, check)
    publish(LOCK, proof(), check)
    print(D, {k: len(v) for k, v in frozen().items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
