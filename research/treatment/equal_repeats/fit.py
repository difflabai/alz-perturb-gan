"""Use the weaker of two measured repeats to train the 16-input bridge."""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

from sampling import ROOT, SEEDS, STUDY, K, data, emit

sys.path.insert(0, str(ROOT / "other_times"))
from combination import ridge, transform

SLOTS = [
    "Fingerprint",
    "Three neighbors",
    "ChemBERTa",
    "Assay networks",
    "CellGemma drug",
    "CellGemma measured",
    "CellGemma generated",
    "Linked measured",
    "Linked generated",
    "PC3",
    "MCF7",
    "PC3 transfer",
    "MCF7 transfer",
    "Full measured",
    "Full generated",
    "Other cells",
]
GENERATED = [6, 8, 14]
MEASURED = [5, 7, 13]
PRIMARY = "Two plates ParticleGAN"
REPAIR = "Two plates diagnostic"
SWAP = "Two plates substitute"
MEAN = "Two plates mean"


def engine():
    # The legacy diagnostic imports the proposal routine through the LUNG path.
    # Always use this checkout's identical search implementation for the call.
    os.environ.setdefault("LUNG", str(ROOT.parent.parent))
    sys.path[:0] = [str(ROOT / "repurpose"), str(ROOT / "flagged_samples")]
    import precision
    from search import propose, spec

    settings = spec()
    if settings["release"] != "0.19.0" or settings["recipe"] != "unified_v17":
        raise ValueError("release settings")
    if (
        propose is not precision.propose
        or precision.sha(precision.prior.__file__) != precision.PRIOR
    ):
        raise ValueError("different search or penalty implementation")
    return propose, precision.diagnostic


def replace(x):
    result = x.copy()
    result[:, GENERATED] = x[:, MEASURED]
    return result


def suffix(seed):
    return "" if seed == SEEDS[0] else " repeat"


def best(scores, values, pairs):
    order = np.argsort(-scores, axis=0, kind="stable")[:K]
    strength = values[order].mean(axis=0)
    success = pairs[order].sum(axis=0)
    ix = np.lexsort((np.arange(len(strength)), -success, -strength))
    return ix, order, strength, success


def bank(train, x, seed):
    propose, diagnostic = engine()
    y = train.target.to_numpy()
    pairs = train.pair.to_numpy()
    fold = train.fold.to_numpy()
    logs = []
    errors = []

    def select(name, options, use, count):
        keep = np.isin(fold, use)
        values = x[keep] @ options.T
        ix, order, a, b = best(values, y[keep], pairs[keep])
        logs.append(
            {
                "seed": seed,
                "method": name,
                "folds": "-".join(map(str, use)),
                "drugs": keep.sum(),
                "proposals": len(options),
                "distinct_picks": len({tuple(sorted(k)) for k in order.T}),
                "best_mean": a[ix[0]],
                "best_expected": b[ix[0]],
                "mean_sd": options.std(axis=0).mean(),
                "failure": "",
            }
        )
        return options[ix[:count]]

    start = np.random.default_rng(seed).uniform(-1, 1, (64, len(SLOTS)))
    examples = select("Two plates initial", start, [0, 1, 2], 24)
    avg = examples.mean(axis=0)
    g = np.random.default_rng(seed + 13).standard_normal((24, 24))
    banks = {
        "Two plates Gaussian": np.clip(avg + g @ (examples - avg) / np.sqrt(23), -1, 1),
        "Two plates random": np.random.default_rng(seed + 14).uniform(
            -1, 1, (24, len(SLOTS))
        ),
    }

    def generate(label):
        try:
            for step, w in propose(examples, seed):
                banks[label if step == 1200 else label + " " + str(step)] = w
            return True
        except RuntimeError as e:
            if "Numerical failure at step" not in str(e):
                raise
            logs.append(
                {"seed": seed, "method": label, "folds": "0-1-2", "failure": str(e)}
            )
            print(STUDY, seed, label, str(e), flush=True)
            return False

    if not generate(PRIMARY):
        with diagnostic(errors):
            generate(REPAIR)
        if not errors:
            raise ValueError("Missing diagnostic")
    chosen = {MEAN: avg}
    for name, options in banks.items():
        first = select(name, options, [3], 4)
        chosen[name] = select(name, first, [4], 1)[0]
    runs = []
    for name, options in {
        "Two plates initial": start,
        "selected examples": examples,
        **banks,
    }.items():
        for i, v in enumerate(options):
            runs.append(
                dict(
                    seed=seed, method=name, index=i, **dict(zip(SLOTS, v, strict=True))
                )
            )
    return {k + suffix(seed): v for k, v in chosen.items()}, logs, runs, errors


def run(check):
    tr, te, fixed = data()
    a = tr[SLOTS].to_numpy()
    b = te[SLOTS].to_numpy()
    test = te[["key", "name", "family", *fixed]].copy()
    if len(SLOTS) != 16 or len(set(SLOTS)) != 16 or len(set(SLOTS) - set(fixed)) != 0:
        raise ValueError("Inputs")
    x, center, scale = transform(a, a)
    z = transform(a, b)[0]
    scales = [
        {"fitting": "all", "slot": k, "center": c, "scale": s}
        for k, c, s in zip(SLOTS, center, scale, strict=True)
    ]
    y = tr.target.to_numpy()
    test["Two plates regression"] = ridge(x, y, z)
    test["Two plates regression measured"] = ridge(replace(x), y, replace(z))
    test["Two plates equal"] = z.mean(axis=1)
    if min(tr.fold.value_counts().reindex(range(5), fill_value=0)) < 10:
        raise ValueError("Too few development drugs")
    fit = a[tr.fold.lt(3)]
    xp, center, scale = transform(fit, a)
    zp = transform(fit, b)[0]
    swap = replace(zp)
    scales.extend(
        {"fitting": "folds 0-2", "slot": k, "center": c, "scale": s}
        for k, c, s in zip(SLOTS, center, scale, strict=True)
    )
    weights = {}
    history = []
    proposal = []
    diag = []
    for seed in SEEDS:
        selected, logs, candidates, events = bank(tr, xp, seed)
        weights.update(selected)
        history.extend(logs)
        proposal.extend(candidates)
        for e in events:
            diag.append({"seed": seed, **e, "indices": json.dumps(e["indices"])})
    for method, v in weights.items():
        test[method] = zp @ v
        for name, control in [
            (PRIMARY, SWAP),
            (REPAIR, "Two plates diagnostic substitute"),
        ]:
            if method in (name, name + " repeat"):
                test[method.replace(name, control)] = swap @ v
    picks = []
    if not np.isfinite(test.iloc[:, 3:]).all().all():
        raise ValueError("Missing prediction")
    for method in test.columns[3:]:
        ranked = test.sort_values(method, ascending=False, kind="stable").head(K)
        picks.append(
            {
                "method": method,
                "keys": "|".join(ranked.key),
                "medicines": "|".join(ranked.name),
            }
        )
    emit(
        "development.csv",
        tr[["key", "family", "fold", "plates", "target", "pair"]],
        check,
    )
    emit("scales.csv", pd.DataFrame(scales), check)
    emit("fit.csv", pd.DataFrame(history), check)
    emit(
        "precision.csv",
        pd.DataFrame(
            diag, columns=["seed", "step", "indices", "saved_min", "recomputed_min"]
        ),
        check,
    )
    emit("proposals.csv.gz", pd.DataFrame(proposal), check)
    emit(
        "weights.csv",
        pd.DataFrame.from_dict(weights, orient="index", columns=SLOTS)
        .rename_axis("method")
        .reset_index(),
        check,
    )
    emit("predictions.csv.gz", test, check)
    emit("picks.csv", pd.DataFrame(picks), check)
    print(STUDY, len(tr), len(te), len(picks), len(diag))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
