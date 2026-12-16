"""Identify comparisons no amount of data could settle, then score all observed labels."""

import argparse
from itertools import product

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from replay import RANKINGS, STUDY, emit, index, lists, read

REPLACE = "Measured substitute"
AVERAGE = "Example mean"
RANDOM = "Random search"
GAUSS = "Gaussian search"
REPS = 5000
SEED = 12152026
BUDGETS = (5, 10, 20, 30, 50, 100)
SINGLE = "all at 10 uM"
DOUBLE = "both levels measured"
SIGNALS = ("CellGemma", "Linked", "Full")
GENERATED = (6, 8, 15)
MEASURED = (5, 7, 14)
REGULAR = "Regression"
SUBSET = "Regression without ParticleGAN"


def contrasts():
    for method, suffix in zip(RANKINGS, ("", " repeat")):
        for control in (REPLACE, AVERAGE, GAUSS, RANDOM):
            yield method, control + suffix
    for group in SIGNALS:
        yield group + " generated", group + " measured"
    yield REGULAR, SUBSET


def load():
    scores = [r for r in read("repurpose/rankings.csv") if r["role"] == "listed"]
    obs = index([r for r in read("repurpose/assays.csv") if r["role"] == "listed"])
    if len(obs) != len(scores) or len({r["key"] for r in scores}) != len(obs):
        raise ValueError("duplicate or missing labels")
    for r in scores:
        entry = obs[r["key"]]
        if any(entry[f] != r[f] for f in ("name", "family")):
            raise ValueError("identity")
        for result in ("target", "lower"):
            v = entry[result]
            label = (
                "unknown"
                if not v
                else ("pass" if float(v) > float(entry["threshold"]) else "fail")
            )
            if entry[result + "_call"] != label:
                raise ValueError("RNA decision")
        if not entry["target"] or not np.isfinite(float(entry["target"])):
            raise ValueError("incomplete main endpoint")
        call = (
            "unknown"
            if not entry["lower"]
            else (
                "pass"
                if entry["target_call"] == entry["lower_call"] == "pass"
                else "fail"
            )
        )
        if call != entry["two_doses"]:
            raise ValueError("lower target")
    measures = [obs[r["key"]] for r in scores]
    methods = lists()
    preds = {k: np.array([float(r[k]) for r in scores]) for k in methods}
    if not all(np.isfinite(x).all() for x in preds.values()):
        raise ValueError("nonfinite score")
    for method, order in orders(preds).items():
        if {scores[i]["key"] for i in order[:10]} != methods[method]:
            raise ValueError("wrong picks")
    verify_models(scores, preds)
    return preds, measures


def verify_models(scores, preds):
    # Reapply the original 16-weight rules to the held-out drugs.
    fit = index([r for r in read("repurpose/inputs.csv") if r["development"]])
    dev = read("repurpose/development.csv")
    roster = index(read("repurpose/universe.csv"))
    if (
        {r["key"] for r in dev} != fit.keys()
        or len(fit) != len(dev)
        or ({roster[k]["family"] for k in fit} & {r["family"] for r in scores})
    ):
        raise ValueError("training overlap")
    y = np.asarray([float(fit[r["key"]]["development"]) for r in dev])
    names = list(preds)[:16]
    raw = np.column_stack([preds[k] for k in names])
    raw_train = np.array([[float(r[k]) for k in names] for r in dev])
    train = np.tanh(
        10 * (raw_train - np.array([float(r["mean"]) for r in dev])[:, None])
    )
    test = np.tanh(10 * (raw - y.mean()))
    swap = test.copy()
    swap[:, GENERATED] = test[:, MEASURED]
    for w in read("repurpose/weights.csv"):
        a = np.asarray([float(w[name]) for name in names])
        m = w["method"]
        np.testing.assert_allclose(test @ a, preds[m], rtol=0, atol=1e-12)
        if m in RANKINGS:
            np.testing.assert_allclose(
                swap @ a, preds[m.replace("ParticleGAN", REPLACE)], rtol=0, atol=1e-12
            )
    for m in (REGULAR, SUBSET):
        cols = [i for i in range(16) if m == REGULAR or i not in GENERATED]
        means = train[:, cols].mean(axis=0)
        design = train[:, cols] - means
        coef = np.linalg.solve(
            design.T @ design + np.eye(len(cols)), design.T @ (y - y.mean())
        )
        np.testing.assert_allclose(
            y.mean() + (test[:, cols] - means) @ coef, preds[m], rtol=0, atol=1e-12
        )


def orders(preds):
    return {m: np.argsort(-s, kind="stable") for m, s in preds.items()}


def controls(preds):
    out = [m for m in preds if not m.startswith("ParticleGAN")]
    if len(out) != 27:
        raise ValueError("comparison set changed")
    return out


def feasible(a, b, controls, margin=2, allowed=None):
    """Is there any one vector of binary outcomes giving the margin in both runs?"""
    use = (a | b) if allowed is None else (a | b) & allowed
    if min(len((p - c) & use) for p, c in product((a, b), controls)) < margin:
        return False
    advantage = lambda s: (
        min(len(p & s) for p in (a, b)) - max(len(c & s) for c in controls)
    )
    if advantage(use) >= margin:
        return True
    ids = sorted(use)
    shape = [
        [(int(k in p) - int(k in c)) for k in ids] for p, c in product((a, b), controls)
    ]
    result = milp(
        c=np.zeros(len(ids)),
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(shape, margin, np.inf),
        options={"presolve": True},
    )
    if result.status == 2:
        return False
    if (
        not result.success
        or advantage({i for i, x in zip(ids, result.x) if x > 0.5}) < margin
    ):
        raise ValueError("unverified feasibility")
    return True


def reach(ordered, labels):
    comparison = controls(ordered)
    pick = {m: set() for m in ordered}
    grid = []
    overlaps = []
    for size in range(1, len(labels) + 1):
        for m, collection in pick.items():
            collection.add(ordered[m][size - 1])
        a, b = [pick[m] for m in RANKINGS]
        others = [pick[k] for k in comparison]
        first, second = [min(len(s - y) for y in others) for s in (a, b)]
        joint = feasible(a, b, others)
        hits = lambda s: sum(int(labels[j]) for j in s)
        values = {m: hits(pick[m]) for m in pick}
        best = max(values[m] for m in comparison)
        shared = {
            f: [k for k in comparison if len(pick[f] - pick[k]) == n]
            for f, n in zip(RANKINGS, [first, second])
        }
        grid.append(
            {
                "budget": size,
                "first_upper": first,
                "repeat_upper": second,
                "first_closest": "|".join(shared[RANKINGS[0]]),
                "repeat_closest": "|".join(shared[RANKINGS[1]]),
                "could_both_gain_two": int(joint),
                "first": values[RANKINGS[0]],
                "repeat": values[RANKINGS[1]],
                "best_control": best,
                "strongest": "|".join(k for k in comparison if values[k] == best),
                "both_margin": min(values[k] for k in RANKINGS) - best,
            }
        )
        for l, r in contrasts():
            x, y = pick[l], pick[r]
            overlaps.append(
                {
                    "budget": size,
                    "left": l,
                    "right": r,
                    "shared": len(x & y),
                    "unique_each": len(x - y),
                    "shared_hits": hits(x & y),
                    "gained": hits(x - y),
                    "dropped": hits(y - x),
                    "left_hits": values[l],
                    "right_hits": values[r],
                    "left_minus_right": values[l] - values[r],
                }
            )
    return grid, overlaps


def weighted_metrics(values, labels, weights):
    # Exact score ties enter together. Integer family weights preserve ties on resampling.
    order = np.argsort(-values, kind="stable")
    ends = np.flatnonzero(np.r_[values[order][1:] != values[order][:-1], True])
    mass = weights[:, order].astype(np.int32)
    total = np.cumsum(mass, axis=1, dtype=np.int32)[:, ends]
    positive = np.cumsum(mass * labels[order], axis=1, dtype=np.int32)[:, ends]
    negative = total - positive
    added = np.diff(positive, axis=1, prepend=0)
    tied = np.diff(negative, axis=1, prepend=0)
    n1 = positive[:, -1]
    n0 = negative[:, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = (added * positive / np.maximum(1, total)).sum(axis=1) / n1
        concordance = (added * (n0[:, None] - negative + 0.5 * tied)).sum(axis=1) / (
            n1 * n0
        )
    return {"average_precision": precision, "concordance": concordance}


def interval(values):
    used = values[1:]
    valid = used[np.isfinite(used)]
    left, right = np.quantile(valid, [0.025, 0.975]) if len(valid) else ("", "")
    return {
        "estimate": values[0] if np.isfinite(values[0]) else "",
        "lower": left,
        "upper": right,
        "equal": int((abs(valid) < 1e-12).sum()),
        "valid": len(valid),
        "missing": len(used) - len(valid),
    }


def metrics(preds, obs, labels, reps=REPS):
    family, ids = np.unique([r["family"] for r in obs], return_inverse=True)
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(
        len(family), np.repeat(1 / len(family), len(family)), size=reps
    )
    w = np.vstack([np.ones((1, len(labels)), dtype=int), counts[:, ids]])
    records = {}
    results = []
    stats = []
    for name, s in preds.items():
        batches = [
            weighted_metrics(s, labels, w[start : start + 250])
            for start in range(0, len(w), 250)
        ]
        records[name] = {k: np.concatenate([v[k] for v in batches]) for k in batches[0]}
    for metric in ("average_precision", "concordance"):
        scores = {m: r[metric] for m, r in records.items()}
        for m, x in scores.items():
            stats.append(dict(method=m, metric=metric, **interval(x)))
        others = controls(preds)
        strongest = np.max([scores[m] for m in others], axis=0)
        weaker = np.minimum(*[scores[m] for m in RANKINGS])
        for m, r in contrasts():
            results.append(
                dict(left=m, right=r, metric=metric, **interval(scores[m] - scores[r]))
            )
        for m in [*RANKINGS, "weaker run"]:
            values = weaker if m == "weaker run" else scores[m]
            results.append(
                dict(
                    left=m,
                    right="best of 27",
                    metric=metric,
                    **interval(values - strongest),
                )
            )
    return stats, results


def gains(ordered, obs, labels):
    for m, r in contrasts():
        for n in BUDGETS:
            if n > len(obs):
                continue
            x, y = set(ordered[m][:n]), set(ordered[r][:n])
            for action, diff in [("added", x - y), ("removed", y - x)]:
                for i in sorted(diff, key=lambda i: obs[i]["name"]):
                    row = obs[i]
                    yield {
                        "budget": n,
                        "left": m,
                        "right": r,
                        "change": action,
                        "key": row["key"],
                        "name": row["name"],
                        "family": row["family"],
                        "hit": int(labels[i]),
                        "lower": row["lower_call"],
                    }


def run(check):
    preds, obs = load()
    rank = orders(preds)
    labels = np.array([int(r["target_call"] == "pass") for r in obs])
    saved = index(read("repurpose/performance.csv"), "method")
    stats, tests = metrics(preds, obs, labels)
    for r in stats:
        if (
            r["metric"] == "average_precision"
            and abs(r["estimate"] - float(saved[r["method"]]["average_precision"]))
            > 1e-12
        ):
            raise ValueError("earlier precision")
    sweep, pairs = reach(rank, labels)
    counts = []
    for m, order in rank.items():
        available = [i for i in order if obs[i]["two_doses"] != "unknown"]
        for n in BUDGETS:
            for panel, subset in [(SINGLE, order), (DOUBLE, available)]:
                if n > len(subset) or (panel == DOUBLE and n != 10):
                    continue
                included = subset[:n]
                called = sum(labels[i] for i in included)
                measured = sum(obs[i]["two_doses"] != "unknown" for i in included)
                both = sum(obs[i]["two_doses"] == "pass" for i in included)
                if (
                    n == 10
                    and panel == SINGLE
                    and (called, measured, both)
                    != tuple(
                        int(saved[m][f])
                        for f in ("hits", "lower_measured", "two_doses")
                    )
                ):
                    raise ValueError("ten")
                counts.append(
                    {
                        "panel": panel,
                        "method": m,
                        "available": len(subset),
                        "budget": n,
                        "hits": called,
                        "lower_measured": measured,
                        "both_hits": both,
                        "key_list": "|".join(obs[i]["key"] for i in included),
                    }
                )
    emit("curve.csv", sweep, check)
    emit("swaps.csv.gz", pairs, check)
    emit("members.csv.gz", list(gains(rank, obs, labels)), check)
    emit("budgets.csv.gz", counts, check)
    emit("ranks.csv", stats, check)
    emit("deltas.csv", tests, check)
    print(
        STUDY,
        len(obs),
        int(sum(labels)),
        sum(x["could_both_gain_two"] for x in sweep),
        sum(x["both_margin"] >= 2 for x in sweep),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
