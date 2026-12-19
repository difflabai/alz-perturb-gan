"""Use released ParticleGAN to propose weight vectors for cross-laboratory warnings."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import Ridge

# isort: off
from model import (
    COMP,
    CKPTS,
    SEEDS,
    FRACTIONS,
    getdata,
    sample_weights,
    read,
    output,
    KEY,
)
from locked import verify_inputs
from search import propose
from release import spec
# isort: on


def design(fraction):
    verify_inputs()
    t = getdata()
    cmp = read(Path(f"components_{fraction}.csv.gz"))
    a = cmp.merge(t, on=["test", *KEY], how="left", validate="1:1")
    if a.family.isna().any():
        raise ValueError("Missing family")
    train = a[a.test.eq("dev")]
    left = a[~a.test.eq("dev")].reset_index(drop=True)
    if not left.warning.isna().all() or set(left.family) & set(train.family):
        raise ValueError("Overlapping families")
    return (
        train[COMP].to_numpy(),
        train.warning.to_numpy(),
        sample_weights(train),
        left,
    )


def name_for(label, seed, step=None):
    suffix = "" if seed == 22 else " repeat"
    return label + suffix + ("" if step in (None, 1200) else f" {step}")


def vectors(fraction, seed, check):
    if os.environ.get("MKL_CBWR") != "COMPATIBLE":
        raise ValueError("Set MKL_CBWR=COMPATIBLE")
    engine = spec()
    if not (engine["release"] == "0.19.0" and engine["recipe"] == "unified_v17"):
        raise ValueError("Changed engine")
    x, y, w, _ = design(fraction)
    rng = np.random.default_rng(seed)
    log = []

    def score(method, vs, order="normal"):
        mixes = softmax(4 * vs, axis=1)
        err = np.average(np.square(x @ mixes.T - y[:, None]), axis=0, weights=w)
        ranked = np.argsort(err, kind="stable")
        for i, v in enumerate(vs):
            log.append(
                dict(
                    fraction=fraction,
                    seed=seed,
                    method=method,
                    order=order,
                    index=i,
                    selected=int(i == ranked[0]),
                    brier=err[i],
                    **dict(zip(COMP, v, strict=True)),
                )
            )
        return vs[ranked[:24]]

    initial = score(name_for("Initial", seed), rng.uniform(-1, 1, (64, 16)))
    center = initial.mean(axis=0, keepdims=True)
    score(name_for("Example mean", seed), center)
    for step in CKPTS:
        score(name_for("Random search", seed, step), rng.uniform(-1, 1, (24, 16)))
        score(
            name_for("Gaussian search", seed, step),
            np.clip(
                center + rng.normal(size=(24, 24)) @ (initial - center) / np.sqrt(23),
                -1,
                1,
            ),
        )
    failure = []
    for attempt in range(2):
        try:
            examples = initial if attempt == 0 else initial[::-1].copy()
            for step, vs in propose(examples, seed):
                if step not in CKPTS:
                    raise ValueError("Unexpected step")
                score(
                    name_for(
                        ("ParticleGAN" if not attempt else "Reordered diagnostic"),
                        seed,
                        step,
                    ),
                    vs,
                    "reversed" if attempt else "normal",
                )
            break
        except RuntimeError as exc:
            if "Numerical failure" not in str(exc):
                raise
            failure.append(str(exc))
    file = Path(f"run_{fraction}_{seed}.json")
    record = {"fraction": fraction, "seed": seed, "failure": failure}
    if not check or "release" in json.loads(file.read_text()):
        record["release"] = engine["release"]
    msg = json.dumps(record, indent=2) + "\n"
    if check:
        if file.read_text() != msg:
            raise ValueError("Failure log changed")
    else:
        file.write_text(msg)
    output(f"proposals_{fraction}_{seed}.csv.gz", pd.DataFrame(log), check)
    print(fraction, seed, "errors", failure, "proposals", len(log), flush=True)


def stack(x, y, w, n):
    reg = Ridge(alpha=0.1, fit_intercept=True, solver="cholesky")
    reg.fit(x[:, :n], y, sample_weight=w)
    theta = np.zeros(len(COMP))
    theta[:n] = reg.coef_
    return reg.intercept_, theta


def build(fraction, check):
    x, y, w, test = design(fraction)
    info = []
    a = test[COMP].to_numpy()
    z = test[
        ["test", "key", "name", "family", "sites", "source", "prism_level", "level"]
    ].copy()

    def add(name, intercept, mix):
        z[name] = np.clip(a @ mix + intercept, 0, 1)
        brier = np.average(np.square(np.clip(x @ mix + intercept, 0, 1) - y), weights=w)
        info.append(
            dict(
                fraction=fraction,
                method=name,
                intercept=intercept,
                development_error=brier,
                **dict(zip(COMP, mix, strict=True)),
            )
        )

    for name, unit in zip(COMP, np.eye(len(COMP)), strict=True):
        add(name, 0, unit)
    ix = int(np.argmin([r["development_error"] for r in info]))
    add("Best component", 0, np.eye(len(COMP))[ix])
    add("Uniform", 0, np.full(len(COMP), 1 / len(COMP)))
    add("Stack without generated", *stack(x, y, w, 14))
    add("Stack", *stack(x, y, w, 16))
    for seed in SEEDS:
        v = read(Path(f"proposals_{fraction}_{seed}.csv.gz"))
        selected = v[v.selected == 1]
        if not selected.method.is_unique:
            raise ValueError("Multiple selections")
        for _, r in selected.iterrows():
            add(r.method, 0, softmax(4 * r[COMP].to_numpy(float)))
            if abs(info[-1]["development_error"] - r.brier) > 1e-10:
                raise ValueError("Changed loss")
    other = read(Path("prism_features.csv.gz"))[["key", "prism_level", "median"]]
    z = z.merge(other, on=["key", "prism_level"], validate="m:1")
    if z.isna().any().any():
        raise ValueError("Missing features")
    print(fraction, "Best", COMP[ix], "number of scores", len(info))
    output(f"predictions_{fraction}.csv.gz", z, check)
    output(f"weights_{fraction}.csv", pd.DataFrame(info), check)
    return z


def select(z, method):
    ranking = z.copy()
    if method == "Highest level":
        ranking["score"] = z.level
    elif method == "Lowest PRISM median":
        ranking["score"] = -z["median"]
    else:
        ranking["score"] = z[method]
    ranking = ranking.sort_values(
        ["score", "key", "prism_level", "level", "source"],
        ascending=[False, True, True, True, True],
    )
    return ranking.drop_duplicates("key").head(10)


def choices(z):
    records = []
    for test, df in z.groupby("test"):
        for name in [*list(z.columns[8:-1]), "Highest level", "Lowest PRISM median"]:
            a = select(df, name)
            if len(a) != 10:
                raise ValueError("Fewer than ten")
            for i, entry in enumerate(a.to_dict("records"), 1):
                records.append(
                    {
                        "test": test,
                        "method": name,
                        "rank": i,
                        "score": entry["score"],
                        **{
                            k: entry[k]
                            for k in [
                                "key",
                                "name",
                                "family",
                                "source",
                                "level",
                                "prism_level",
                                "median",
                            ]
                        },
                    }
                )
    return pd.DataFrame(records)


def predict(check):
    verify_inputs()
    for p in FRACTIONS:
        build(p, check)
    # Re-read displayed probabilities before resolving ties.
    z = read(Path("predictions_100.csv.gz"))
    picks = choices(z)
    output("picks.csv", picks, check)
    leaders = picks[
        (picks.test == "Sanger")
        & picks.method.isin(
            [
                "Best component",
                "ParticleGAN",
                "ParticleGAN repeat",
                "Stack without generated",
                "Lowest PRISM median",
            ]
        )
    ]
    for k, g in leaders.groupby("method"):
        print(k, list(g.name.head(3)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=int, choices=FRACTIONS)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.run:
        vectors(args.run, args.seed, args.check)
    else:
        predict(args.check)
