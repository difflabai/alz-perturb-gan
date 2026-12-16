"""Train using earlier drug predictions and the locked protein evidence only."""

import argparse
import sys

import numpy as np
import pandas as pd

from common import HERE, ROOT, STUDY, dump, read, sha
from panel import (
    BASE,
    FRACS,
    FRESH,
    FULL,
    MEAN,
    MIS,
    NEAR,
    OMIT,
    PRIMARY,
    PURE,
    REPEAT,
    SEEDS,
    SLOTS,
    SUB,
    at_fraction,
    get_inputs,
    omitted,
    permute,
    swapped,
    transform,
    transformed,
)


def ridge(x, y, z, penalty=10.0):
    avg = x.mean(0)
    centered = x - avg
    coef = np.linalg.solve(
        centered.T @ centered + np.eye(x.shape[1]) * penalty,
        centered.T @ (y - y.mean()),
    )
    return (z - avg) @ coef + y.mean()


def calibrate(x, y, z, w):
    a = x @ w.T
    b = z @ w.T
    m = a.mean(0)
    var = ((a - m) ** 2).sum(0)
    cov = (a - m).T @ (y - y.mean())
    slope = np.maximum(
        0, np.divide(cov, var, out=np.zeros_like(cov), where=var > 1e-15)
    )
    return y.mean() + (b - m) * slope, y.mean() - m * slope, slope


def proposal_sets(tr, seed, x, earlier):
    from search import propose, spec

    meta = spec()
    if meta["recipe"] != "unified_v17" or meta["release"] != "0.18.1":
        raise ValueError("ParticleGAN settings")
    y = tr.direct.to_numpy()
    fold = tr.fold.to_numpy()
    base = fold < 3
    if earlier:
        x = omitted(x)
    initial = np.random.default_rng(seed).uniform(-1, 1, (64, 16))
    log = []

    def select(w, split, count, name):
        mask = base if split == 0 else fold == split
        if not mask.any():
            raise ValueError("empty fold")
        pred, _, slope = calibrate(x[base], y[base], x[mask], w)
        err = ((pred - y[mask, None]) ** 2).mean(axis=0)
        idx = np.argsort(err, kind="stable")
        log.append(
            {
                "seed": seed,
                "method": name,
                "fold": "0-2" if split == 0 else str(split),
                "drugs": int(mask.sum()),
                "proposals": len(w),
                "distinct": len(np.unique(w, axis=0)),
                "flat": int((slope == 0).sum()),
                "best_mse": err[idx[0]],
                "keep": count,
                "failure": "",
            }
        )
        return w[idx[:count]]

    examples = select(initial, 0, 24, "Initial")
    avg = examples.mean(0)
    g = np.random.default_rng(seed + 13).standard_normal((24, 24))
    banks = (
        {}
        if earlier
        else {
            "Target Gaussian": np.clip(avg + g @ (examples - avg) / np.sqrt(23), -1, 1),
            "Target random": np.random.default_rng(seed + 14).uniform(-1, 1, (24, 16)),
        }
    )
    for retry in (False, True):
        if retry:
            banks = {k: v for k, v in banks.items() if "ParticleGAN" not in k}
        prefix = (FRESH if earlier else PRIMARY) + (" retry" if retry else "")
        try:
            for step, w in propose(examples[::-1].copy() if retry else examples, seed):
                banks[prefix + (" " + str(step) if step != 1200 else "")] = w
            break
        except RuntimeError as err:
            if "Numerical failure at step" not in str(err):
                raise
            log.append(
                {"seed": seed, "method": prefix, "fold": "0-2", "failure": str(err)}
            )
    ordered = {"Initial": initial, "Selected examples": examples, **banks}
    trajectory = [
        dict(seed=seed, method=k, index=i, **dict(zip(SLOTS, row)))
        for k, w in ordered.items()
        for i, row in enumerate(w)
    ]
    selected = {} if earlier else {"Target example mean": avg}
    for name, w in banks.items():
        shortlist = select(w, 3, 4, name)
        selected[name] = select(shortlist, 4, 1, name)[0]
    for row in trajectory + log:
        row["search"] = "original signals" if earlier else "all"
    return selected, trajectory, log


def basic(tr, te):
    aa, bb, x, z = transformed(tr, te)
    y = aa.direct.to_numpy()
    estimate = bb[NEAR].fillna(y.mean()).to_numpy()
    result = {MEAN: np.full(len(te), y.mean()), NEAR: estimate}
    for name, idx in [
        (BASE, list(range(12))),
        (FULL, list(range(16))),
        (MIS, [*range(12), 15]),
        ("Ridge proxy", [*range(12), 12, 13]),
        ("Ridge shared", [*range(12), 14]),
        ("Ridge targets", list(range(12, 16))),
        ("Proxy alone", [12]),
        ("Generated proxy alone", [13]),
    ]:
        result[name] = ridge(x[:, idx], y, z[:, idx])
    result[PURE] = ridge(swapped(x), y, swapped(z))
    for col in ["local"]:
        a = aa[[*SLOTS, col]].to_numpy(float)
        b = bb[[*SLOTS, col]].to_numpy(float)
        if np.isfinite(a[:, -1]).any() and np.isfinite(b[:, -1]).any():
            idx = [*range(12), 16]
            result["Ridge matching cell"] = ridge(
                transform(a, a)[:, idx], y, transform(a, b)[:, idx]
            )
    return result


def drawn(tr, te):
    perm = {}
    rng = np.random.default_rng(74121)
    for step in range(200):
        a, b = permute(tr, rng), permute(te, rng)
        _, _, x, z = transformed(a, b)
        perm[f"random{step + 1}"] = ridge(x, tr.direct.to_numpy(), z)
    return pd.concat([te[["key"]], pd.DataFrame(perm)], axis=1)


def prepare(tr):
    keep = tr.fold.lt(3)
    a, b, x, z = transformed(tr[keep], tr[~keep])
    arg = pd.concat([a.key, b.key], ignore_index=True)
    if len(set(arg)) != len(tr):
        raise ValueError("split")
    indexed = pd.Index(arg).get_indexer(tr.key)
    if min(indexed) < 0:
        raise ValueError("rows")
    return np.vstack([x, z])[indexed]


def run(check, refit):
    tr, te = get_inputs()
    sys.path.insert(0, str(ROOT / "repurpose"))
    scores = {}
    learn = []
    for pct in FRACS:
        left = at_fraction(tr, pct)
        values = basic(left, te)
        for name, pred in values.items():
            learn.append(
                pd.DataFrame(
                    {
                        "percent": pct,
                        "drugs": len(left),
                        "families": left.family.nunique(),
                        "method": name,
                        "key": te.key,
                        "forecast": pred,
                    }
                )
            )
        if pct == 100:
            scores.update(values)
    dump("learning.csv.gz", pd.concat(learn, ignore_index=True), check)
    random = drawn(tr, te)
    dump("shuffled.csv.gz", random, check)
    _, _, x, z = transformed(tr, te)
    y = tr.direct.to_numpy()
    weights = []

    def record(name, vector, control="all"):
        fn = {"all": lambda v: v, "original": omitted, "measured": swapped}[control]
        p, intercept, slope = calibrate(fn(x), y, fn(z), vector[None, :])
        if name in scores:
            raise ValueError("duplicate")
        scores[name] = p[:, 0]
        weights.append(
            dict(
                model=name,
                inputs=control,
                intercept=intercept[0],
                slope=slope[0],
                **dict(zip(SLOTS, vector)),
            )
        )

    record("Target uniform", np.ones(16) / 16)
    if refit:
        trace = []
        logs = []
        sel = prepare(tr)
        for seed in SEEDS:
            for earlier in [False, True]:
                chosen, trajectory, tries = proposal_sets(tr, seed, sel, earlier)
                trace.extend(trajectory)
                logs.extend(tries)
                for method, w in chosen.items():
                    m = method + REPEAT[seed]
                    record(m, w, "original" if earlier else "all")
                    if m.startswith(PRIMARY):
                        record(m.replace(PRIMARY, SUB), w, "measured")
                        record(m.replace(PRIMARY, OMIT), w, "original")
        dump("proposals.csv.gz", pd.DataFrame(trace), check)
        dump("attempts.csv", pd.DataFrame(logs), check)
    else:
        if not check:
            raise ValueError("regeneration needs --refit")
        for r in read("weights.csv").to_dict("records")[1:]:
            record(r["model"], np.array([r[k] for k in SLOTS]), r["inputs"])
    dump("weights.csv", pd.DataFrame(weights), check)
    if not all(np.isfinite(v).all() for v in scores.values()):
        raise ValueError("predictions")
    pred = pd.concat([te[["key", "name", "family"]], pd.DataFrame(scores)], axis=1)
    dump("predictions.csv", pred, check)
    old = read(
        "../lower_dose/inputs.csv",
        usecols=lambda col: (
            col
            not in {
                "high_plates",
                "low_plates",
                "low_uM",
                "direct",
                "separate",
                "adjusted_direct",
                "adjusted_separate",
                "name",
                "family",
                "inchikey",
            }
        ),
    )
    if not old.key.equals(te.key) or len(old.columns) != 34:
        raise ValueError("earlier order")
    chooser = {
        **scores,
        **{"Original " + m: old[m].to_numpy() for m in old.columns[1:]},
    }
    if list(te.key) != sorted(te.key):
        raise ValueError("ties")
    orders = {
        name: list(te.key.iloc[np.argsort(-value, kind="stable")])
        for name, value in chooser.items()
    }
    dump("orders.json", orders, check)
    picks = {}
    for group, mask in [
        ("all", te.key.notna()),
        ("with proxy", te[SLOTS[12]].notna()),
        ("unseen targets", te.unseen),
    ]:
        keys = set(te.key[mask])
        if len(keys) >= 10:
            picks[group] = {
                k: [key for key in v if key in keys][:10] for k, v in orders.items()
            }
    dump("picks.json", picks, check)
    names = [
        "PLAN.md",
        "MODELS.md",
        "roster.json",
        "by_drug.csv",
        "link_scores.csv",
        "inputs.csv",
        "train.csv",
        "neighbors.csv",
        "attempts.csv",
        "learning.csv.gz",
        "proposals.csv.gz",
        "weights.csv",
        "predictions.csv",
        "shuffled.csv.gz",
        "orders.json",
        "picks.json",
        "panel.py",
        "predict.py",
        "common.py",
        "summaries.py",
        "binding.py",
    ]
    dump(
        "lock.json",
        {
            "study": STUDY,
            "held": len(te),
            "fit": len(tr),
            "earlier": 33,
            "models": len(scores),
            "ranks": len(orders),
            "subsets": list(picks),
            "files": {n: sha(HERE / n) for n in names},
        },
        check,
    )
    print(STUDY, len(orders), list(picks), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    p.add_argument("--refit", action="store_true")
    a = p.parse_args()
    run(not a.write, a.refit)
