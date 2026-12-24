"""Does pathology stage carry predictive information outside the critic?"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from metrics import N_BOOT, SEED, donor_profiles, group_average
from prepare import array_file, check
from score import GROUPS, MANIFEST, SEEDS, STEPS, read_split, write_csv

ORDER = np.array(list(itertools.permutations(range(4))))
BASELINES = ("observed", "pooled", "shrinkage")


def shrink(train, labels):
    """Train-only leave-one-donor-out coefficient for a convex mixture of means."""
    n = np.bincount(labels)[labels, None]
    check(n.min() > 1, "Cannot hold one donor out per training stage")
    stage = group_average(train, labels)
    overall = train.mean(0)
    own = (stage[labels] * n - train) / (n - 1)
    other = (train.sum(0) - train) / (len(train) - 1)
    x, y = own - other, train - other
    denom = (x * x / n).sum()
    weight = float(np.clip((x * y / n).sum() / denom, 0.0, 1.0)) if denom > 0 else 0.0
    return weight, overall + weight * (stage - overall)


def load_cv(inputs):
    chunks = []
    seen = set()
    for fold in GROUPS["cv"]:
        a, b, digest = read_split(inputs, fold)
        check(not seen.intersection(b["ids"]), "Duplicate held donor")
        seen.update(b["ids"])
        chunks.append(
            {
                "fold": fold,
                "source": digest,
                "sd": a["sd"],
                "train": donor_profiles(a)["profile"] / a["sd"],
                "held": donor_profiles(b)["profile"] / a["sd"],
                "tr_stage": a["stage"],
                "te_stage": b["stage"],
                "tr_id": a["ids"],
                "te_id": b["ids"],
            }
        )
    check(len(seen) == 37, "Incomplete coverage")
    return chunks


def split_labels(chunks, n):
    """Rows contain complete, consistent rearrangements of the 37 people."""
    held_ids = np.concatenate([c["te_id"] for c in chunks])
    position = {k: j for j, k in enumerate(held_ids)}
    check(len(position) == len(held_ids), "A donor was held out twice")
    draws = np.empty((n + 1, len(held_ids)), dtype=np.int16)
    rng = np.random.default_rng(SEED)
    for c in chunks:
        j = [position[k] for k in c["te_id"]]
        draws[0, j] = c["te_stage"]
        draws[1:, j] = rng.permuted(np.broadcast_to(c["te_stage"], (n, len(j))), axis=1)
    for c in chunks:
        train, held = (
            draws[:, [position[k] for k in c[which]]] for which in ("tr_id", "te_id")
        )
        check(np.array_equal(train[0], c["tr_stage"]), "Inconsistent stage labels")
        yield train, held


def permuted_error(x, y, train, held, group_n):
    """Vectorize across assignments with donor Gram matrices, avoiding a gene copy per draw."""
    size = x.shape[1]
    xx = x @ x.T / size
    xy = x @ y.T / size
    yy = (y * y).mean(1)
    m = (train[:, None, :] == np.arange(4)[None, :, None]).astype(float)
    m /= m.sum(2, keepdims=True)
    stage_sq = np.sum((m @ xx) * m, 2)
    idx = np.arange(len(train))[:, None]
    offset = stage_sq[idx, held]
    cross = (m @ xy)[idx, held, np.arange(len(y))]
    weight = 0.25 / group_n[held]
    a = np.sum((yy + offset - 2 * cross) * weight, 1)
    b = np.sum(np.mean((y - x.mean(0)) ** 2, axis=1) * weight, 1)
    return np.stack([a, b])


def permutation(chunks, group_n, n=N_BOOT):
    sq = sum(
        permuted_error(c["train"], c["held"], train, held, group_n)
        for c, (train, held) in zip(chunks, split_labels(chunks, n), strict=True)
    )
    check(
        np.isfinite(sq).all() and sq[1].min() > 0 and sq[0].min() >= 0,
        "Invalid squared errors",
    )
    gain = 100 * (1 - np.sqrt(sq[0] / sq[1]))
    real, ref = gain[0], gain[1:]
    lo, mid, hi = np.quantile(ref, [0.025, 0.5, 0.975])
    return {
        "donors": int(group_n.sum()),
        "seed": SEED,
        "draws": n,
        "measured_rmse": float(np.sqrt(sq[0, 0])),
        "pooled_rmse": float(np.sqrt(sq[1, 0])),
        "gain_pct": float(real),
        "permuted_lo": float(lo),
        "permuted_median": float(mid),
        "permuted_hi": float(hi),
        "at_least_as_good": int((ref >= real - 1e-10).sum()),
        "tail_fraction_plus_one": float((1 + (ref >= real - 1e-10).sum()) / (n + 1)),
    }


def parts(pred, actual, stage, group_n):
    """Decompose the sum of squared errors, retaining global person weights."""
    w = 0.25 / group_n[stage]
    avg = group_average(actual, stage)
    ws = np.bincount(stage, w, minlength=4)
    check(np.all(ws > 0), "Stage missing in fold")
    wsum = ws.sum()
    a, b = [np.average(t, axis=0, weights=ws) for t in (avg, pred)]
    fx, fy = pred - b, avg - a

    def ss(x, weight):
        return np.sum(weight * np.mean(x**2, axis=-1), axis=-1)

    within = ss(actual - avg[stage], w)
    offset = wsum * np.mean((b - a) ** 2)
    shape = ss(fx - fy, ws)
    targets = ss(fy, ws)
    forecasts = ss(fx, ws)
    if np.array_equal(pred, np.broadcast_to(pred[0], pred.shape)):
        forecasts = 0.0
    sq = within + offset + shape
    direct = ss(pred[stage] - actual, w)
    losses = within + ss(pred[ORDER] - avg[None, :, :], ws)
    check(
        np.isclose(sq, direct, atol=1e-12) and np.isclose(sq, losses[0], atol=1e-12),
        "Unbalanced decomposition",
    )
    check(
        np.isclose(within + offset + targets, ss(actual - b, w), atol=1e-12),
        "Invalid centroid",
    )
    return np.array([within, offset, shape, targets, forecasts]), losses


def aggregate(arm, values, losses):
    within, offset, shape, target, spread = values
    mse = within + offset + shape
    blind = within + offset + target
    check(mse >= 0 and blind > 0 and abs(losses[0] - mse) < 1e-10, "Bad loss")
    cos = (
        (spread + target - shape) / (2 * np.sqrt(spread * target))
        if spread * target > 0
        else None
    )
    if cos is not None:
        check(abs(cos) <= 1.0000001, "Bad stage alignment")
    return {
        "arm": arm,
        "profile_rmse": np.sqrt(mse),
        "within_mse": within,
        "centroid_mse": offset,
        "stage_mse": shape,
        "observed_stage_rms": np.sqrt(target),
        "model_stage_rms": np.sqrt(spread),
        "stage_cosine": cos,
        "own_centroid_rmse": np.sqrt(blind),
        "gain_using_stage_pct": 100 * (1 - np.sqrt(mse / blind)),
        "permutations_as_good": int((losses[1:] <= mse + 1e-12).sum()),
    }


def samples(base, pred):
    a = base
    w, mixed = shrink(a["train"], a["tr_stage"])
    yield "observed", [group_average(a["train"], a["tr_stage"])], None
    yield "pooled", [np.repeat(a["train"].mean(0)[None, :], 4, axis=0)], None
    yield "shrinkage", [mixed], w
    if pred is not None:
        step = STEPS["cv"][-1]
        for arm in MANIFEST["cv"]:
            forecasts = []
            for s in SEEDS:
                path = pred / a["fold"] / f"{arm}-{s}-{step}.npz"
                q = array_file(path)
                check(
                    q["fold"] == a["fold"]
                    and q["arm"] == arm
                    and q["seed"] == s
                    and q["step"] == step
                    and q["training"] == a["source"],
                    "Wrong predictions",
                )
                forecasts.append(q["profile"] / a["sd"])
            yield arm, forecasts, None


def benchmark(chunks, group_n, pred):
    comps = defaultdict(list)
    perms = defaultdict(list)
    shrinkage = []
    for a in chunks:
        for k, forecasts, w in samples(a, pred):
            result = [parts(x, a["held"], a["te_stage"], group_n) for x in forecasts]
            values, losses = [np.mean(v, axis=0) for v in zip(*result)]
            comps[k].append(values)
            perms[k].append(losses)
            if w is not None:
                z = a["te_stage"]
                mse = np.mean((forecasts[0][z] - a["held"]) ** 2, axis=1)
                shrinkage.append(
                    {
                        "fold": a["fold"],
                        "weight": w,
                        "profile_rmse": np.sqrt(group_average(mse, z).mean()),
                    }
                )
    return [
        aggregate(k, np.sum(v, axis=0), np.sum(perms[k], axis=0))
        for k, v in comps.items()
    ], shrinkage


def run(inputs, pred, out, scored):
    chunks = load_cv(inputs)
    group_n = np.bincount(np.concatenate([c["te_stage"] for c in chunks]))
    check(list(group_n) == [4, 5, 9, 19], "Wrong cohort")
    summaries, alpha = benchmark(chunks, group_n, pred)
    control = permutation(chunks, group_n)
    errors = {row["arm"]: row["profile_rmse"] for row in summaries}
    check(
        np.isclose(errors["pooled"], control["pooled_rmse"], rtol=1e-10)
        and np.isclose(errors["observed"], control["measured_rmse"], rtol=1e-10),
        "Permutation scores disagree",
    )
    if pred is not None:
        with (scored / "results.csv").open() as f:
            final = {
                r["arm"]: float(r["profile_rmse"])
                for r in csv.DictReader(f)
                if r["study"] == "cv" and int(r["step"]) in (0, STEPS["cv"][-1])
            }
        check(
            set(final) == set(errors) - {"shrinkage"}
            and all(abs(errors[k] - v) < 1e-9 for k, v in final.items()),
            "Inconsistent with primary results",
        )
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "components.csv", summaries)
    write_csv(out / "shrinkage.csv", alpha)
    (out / "permutation.json").write_text(
        json.dumps(control, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(control))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "pred", "out", "scored"):
        p.add_argument("--" + name, required=name in ("inputs", "out"), type=Path)
    a = p.parse_args()
    if (a.pred is None) != (a.scored is None):
        p.error("Specify both --pred and --scored, or omit both for measured controls")
    run(**vars(a))
