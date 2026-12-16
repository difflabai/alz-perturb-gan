"""Select weight vectors and register lists without loading held RNA outcomes."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import Ridge

from comparison import (
    COMP,
    FRACTIONS,
    KEY,
    SEEDS,
    STUDIES,
    chosen,
    groupings,
    identifier,
    membership,
    output,
    read,
    sha,
    verify,
    weights,
)

ROUNDS = {"copd": "2026-12-16-flag-lung", "osteo": "2026-12-16-flag-bone"}
IDS = [*KEY, "family", "name", "available", "context", "within"]


def save(path, obj, check):
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if check:
        if path.read_text() != text:
            raise ValueError("Changed " + str(path))
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(text)


def fit(frac, current, check):
    t = read(f"estimates_{frac}.csv.gz")
    if not t.direct.notna().equals(t.role.eq("development")):
        raise ValueError("Forbidden labels")
    train = t[t.role.eq("development")]
    test = t[t.role.eq("listed")].reset_index(drop=True)
    test["within"] = membership(current, test).astype(int)
    pred = test[IDS].copy()
    mix = []
    w = weights(train)
    x, y, a = train[COMP].to_numpy(), train.direct.to_numpy(), test[COMP].to_numpy()

    def add(name, vector, intercept=0.0):
        if name in pred:
            raise ValueError(name)
        error = np.average((np.clip(x @ vector + intercept, -1, 1) - y) ** 2, weights=w)
        mix.append(
            dict(
                percent=frac,
                method=name,
                development=error,
                intercept=intercept,
                **dict(zip(COMP, vector, strict=True)),
            )
        )
        pred[name] = np.clip(a @ vector + intercept, -1, 1)
        return error

    identity = np.eye(len(COMP))
    for name, v in zip(COMP, identity, strict=True):
        add(name, v)
    best = int(np.argmin([q["development"] for q in mix]))
    add("Best component", identity[best])
    add("Uniform", np.full(len(COMP), 1 / len(COMP)))
    for n, title in [(13, "Stack without generated"), (16, "Stack")]:
        m = Ridge(alpha=0.01, solver="cholesky").fit(x[:, :n], y, sample_weight=w)
        add(title, np.r_[m.coef_, np.zeros(len(COMP) - n)], m.intercept_)
    for s in SEEDS:
        pp = read(f"proposals_{frac}_{s}.csv.gz")
        p = read(f"diagnostic_{frac}_{s}.csv.gz")
        for (label, step), g in pd.concat([pp, p]).groupby(["method", "step"]):
            z = g[g.selected.eq(1)]
            if len(z) != 1 or z.error.iloc[0] != g.error.min():
                raise ValueError("Wrong proposal")
            method = (
                label
                + (" repeat" if s == 251 else "")
                + (" " + str(step) if step not in [0, 1200] else "")
            )
            coeff = softmax(4 * z[COMP].to_numpy()[0])
            loss = add(method, coeff)
            if abs(loss - z.error.iloc[0]) > 1e-12:
                raise ValueError("Changed loss")
    output(f"predictions_{frac}.csv.gz", pred, check)
    output(f"weights_{frac}.csv", pd.DataFrame(mix), check)
    print(frac, len(train), len(pred), COMP[best], len(mix))


def register(check):
    pred = read("predictions_100.csv.gz")
    methods = read("weights_100.csv").method.tolist()
    u = pred[pred.available.gt(0)]
    name = Path("../../rounds")
    allp = []
    n = []
    files = [
        "PLAN.md",
        "METHODS.md",
        "PRECISION.md",
        "precision.py",
        "lock_lists.py",
        "TRAINING.sha256",
        "INPUTS.sha256",
        "peaks.csv",
    ]
    for f in FRACTIONS:
        files.extend([f"predictions_{f}.csv.gz", f"weights_{f}.csv"])
        for s in SEEDS:
            files.extend(
                [
                    f"proposals_{f}_{s}.csv.gz",
                    f"diagnostic_{f}_{s}.csv.gz",
                    f"run_{f}_{s}.json",
                    f"precision_{f}_{s}.json",
                ]
            )
    for d in STUDIES:
        for scope, t in groupings(u[u.study.eq(d)]).items():
            n.append([d, scope, len(t), t.key.nunique(), t.family.nunique()])
            ranking = {}
            for m in methods:
                p = chosen(t, m)
                if len(p) != min(10, t.key.nunique()):
                    raise ValueError("Budget")
                ids = [identifier(row) for row in p.itertuples()]
                ranking[m] = ids
                q = p[KEY + ["name", "family"]].copy()
                q["id"] = ids
                q["scope"] = scope
                q["method"] = m
                q["rank"] = np.arange(1, len(p) + 1)
                q["predicted"] = p[m].to_numpy()
                allp.append(q)
            if scope != "in range":
                continue
            tissue = "lung" if d == "copd" else "bone"
            info = {
                "title": f"Can a flagged {tissue} sample predict a passing plate?",
                "endpoint": "A hit means the gene score on other plates passed the target for one concentration. It cannot establish benefit in people.",
                "design": f"Each method chose ten of {t.key.nunique()} medicines within the estimated blood range. We held out chemical families. Reordered runs and precision checks are diagnostics.",
                "source": "research/treatment/flagged_samples/PLAN.md",
            }
            for stem, obj in [("picks", ranking), ("round", info)]:
                path = name / ROUNDS[d] / (stem + ".json")
                save(path, obj, check)
                files.append(str(path))
    p = pd.concat(allp, ignore_index=True)
    output("shortlists.csv.gz", p, check)
    files.append("shortlists.csv.gz")
    save(
        Path("freeze.json"),
        {"coverage": n, "hashes": {f: sha(f) for f in files}},
        check,
    )
    print(n)


def plan(check):
    verify("INPUTS.sha256")
    verify("TRAINING.sha256")
    current = read("peaks.csv")
    for f in FRACTIONS:
        fit(f, current, check)
    register(check)


def collect(check):
    parts = []
    for d, k in zip(["copd", "osteo", "alz"], ["LUNG", "BONE", "NEURON"], strict=True):
        parts.append(
            read(
                Path(os.environ[k]) / "research/treatment/exposure_gaps/current.csv"
            ).assign(study=d)
        )
    t = pd.concat(parts, ignore_index=True)
    output(
        "peaks.csv",
        t[["study", "key", "name", "result", "reference", "free_peak_min_uM"]],
        check,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.collect:
        collect(args.check)
    plan(args.check)
