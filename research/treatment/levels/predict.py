"""Freeze lower-dose predictions and measurement choices without the answers."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from models import (
    ARCHIVE,
    BEST,
    HERE,
    NAMES,
    PRIMARY,
    REPEAT,
    RIDGE,
    ROUND,
    develop,
    digest,
    features,
    inputs,
    one_per_drug,
    ridge,
    weights,
)
from prepare import packed

from release import spec  # isort: skip
from search import propose  # isort: skip

TITLES = {"alz": "Alzheimer’s", "copd": "COPD", "osteo": "Osteoporosis"}


def save(path, v):
    path.write_text(json.dumps(v, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def preferences(seed, dev, x, test):
    y = dev.train_y.to_numpy()
    w = weights(dev)
    rng = np.random.default_rng(seed)
    predictions = {}
    records = []

    def run(name, v):
        decision = softmax(4 * v, axis=1)
        loss = np.average(abs(x @ decision.T - y[:, None]), axis=0, weights=w)
        order = np.argsort(loss, kind="stable")
        for j, err in enumerate(loss):
            records.append(
                {
                    "seed": seed,
                    "method": name,
                    "index": j,
                    "selected": j == order[0],
                    "mae": err,
                    **dict(zip(NAMES, v[j])),
                }
            )
        predictions[name] = test @ decision[order[0]]
        return v[order[:24]]

    suffix = "" if seed == 22 else " repeat"
    initial = run("Best initial" + suffix, rng.uniform(-1, 1, (64, 16)))
    center = initial.mean(0, keepdims=True)
    run("Example mean" + suffix, center)
    run("Random search" + suffix, rng.uniform(-1, 1, (24, 16)))
    run(
        "Gaussian search" + suffix,
        np.clip(
            center + rng.normal(size=(24, 24)) @ (initial - center) / np.sqrt(23), -1, 1
        ),
    )
    failure = None
    try:
        for step, v in propose(initial, seed):
            name = (PRIMARY if seed == 22 else REPEAT) + (
                "" if step == 1200 else " " + str(step)
            )
            run(name, v)
    except RuntimeError as exc:
        if "Numerical failure" not in str(exc):
            raise
        failure = str(exc)
        try:
            for step, v in propose(initial[::-1].copy(), seed):
                run(f"Reordered {seed} step {step}", v)
        except RuntimeError as other:
            if "Numerical failure" not in str(other):
                raise
            failure += f", reordered run: {other}"
    return predictions, records, failure


def main(bridge):
    if os.environ.get("MKL_CBWR") != "COMPATIBLE":
        raise ValueError("Use MKL_CBWR=COMPATIBLE")
    meta = json.loads((ARCHIVE / "freeze.json").read_text())
    study = meta["study"]
    cfg = spec()
    # The frozen example list keeps the release that produced it.
    assert meta["release"] == "0.18.1" and cfg["release"] == "0.19.0"
    assert cfg["recipe"] == meta["recipe"] == "unified_v17"
    u, t = inputs()
    dev, q, x, test, curve = develop(t, features(bridge, u, study))
    curve.to_csv(HERE / "learning.csv", index=False)
    w, y = weights(dev), dev.train_y.to_numpy()
    errs = np.average(abs(x - y[:, None]), axis=0, weights=w)
    best = NAMES[np.argmin(errs)]
    predictions = dict(zip(NAMES, test.T))
    predictions[BEST] = predictions[best]
    _, predictions[RIDGE] = ridge(x, y, w, test)
    # A measured-only stack excludes both generated neighbors and the joint kernel.
    _, predictions["Stack without generated cells"] = ridge(
        x[:, :14], y, w, test[:, :14]
    )
    rows = []
    failures = {}
    for seed in (22, 251):
        p, r, exc = preferences(seed, dev, x, test)
        predictions.update(p)
        rows.extend(r)
        if exc:
            failures[str(seed)] = exc
            print(exc)
    ready = pd.concat(
        [
            q[["key", "name", "role", "family", "level", "peak"]],
            pd.DataFrame(predictions),
        ],
        axis=1,
    )
    (HERE / "predictions.csv.gz").write_bytes(packed(ready))
    (HERE / "proposals.csv.gz").write_bytes(packed(pd.DataFrame(rows)))
    oof = pd.concat(
        [
            dev[["key", "level", "train_y"]].reset_index(drop=True),
            pd.DataFrame(x, columns=NAMES),
        ],
        axis=1,
    )
    (HERE / "development.csv.gz").write_bytes(packed(oof))
    fixed = one_per_drug(ready)
    top = {
        name: fixed.sort_values([name, "key"], ascending=[False, True])
        .key.head(10)
        .to_list()
        for name in predictions
    }
    ROUND.mkdir(exist_ok=True)
    save(ROUND / "picks.json", top)
    save(
        ROUND / "round.json",
        {
            "title": TITLES[study] + " · predicting a missing concentration",
            "endpoint": f"Measured 24-hour RNA opposition in {meta['target_line']} above {meta['cutoff']:.6f} at the available lower level nearest 1 µM. Full precision in the freeze.",
            "design": f"Retrospective masking of {len(fixed)} listed drugs. Every method sees the same 10 µM reading and chooses ten drugs to measure. These are single laboratory readings.",
            "source": "research/treatment/levels/PROTOCOL.md",
        },
    )
    save(
        HERE / "freeze.json",
        {
            "study": study,
            "release": cfg["release"],
            "recipe": cfg["recipe"],
            "failures": failures,
            "cutoff": meta["cutoff"],
            "best": best,
            "development_mae": dict(zip(NAMES, errs)),
            "methods": list(predictions),
            "picks": digest(ROUND / "picks.json"),
            "inputs": {
                k: digest(HERE / k)
                for k in (
                    "PROTOCOL.md",
                    "inputs.csv.gz",
                    "learning.csv",
                    "development.csv.gz",
                    "predictions.csv.gz",
                    "proposals.csv.gz",
                )
            },
        },
    )
    print(study, best, len(top), "methods", len(fixed), "drugs", failures)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bridge", type=Path)
    main(p.parse_args().bridge)
