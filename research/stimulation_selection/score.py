"""Compare held-person predictions and summarize paired changes and decisions."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
CUTOFF = 988.15


def interval(x):
    mean = x.mean()
    margin = stats.t.ppf(0.975, len(x) - 1) * stats.sem(x)
    return {
        "n": len(x),
        "mean": float(mean),
        "ci": [float(mean - margin), float(mean + margin)],
    }


def difference(a, b):
    v, w = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (v + w) ** 2 / (v * v / (len(a) - 1) + w * w / (len(b) - 1))
    delta = a.mean() - b.mean()
    half = stats.t.ppf(0.975, df) * np.sqrt(v + w)
    return {
        "difference": float(delta),
        "ci": [float(delta - half), float(delta + half)],
    }


def summarize(rows):
    n = len(rows)
    speed = np.vstack(
        [
            (rows[a] + rows[b]) / 2
            for a, b in [("BT1", "BUT1"), ("UT1", "UUT1"), ("ST1", "SUT1")]
        ]
    )
    band = speed > CUTOFF
    slow = rows["published_slow"].astype(bool)
    ad = rows["diagnosis"] == "AD"
    # Keep time, period and change orientation explicit at extraction.
    active = rows["MMSE3"] - rows["MMSEB1"]
    sham = rows["MMSES3"] - rows["MMSES1"]
    y = active - sham
    near = (rows["MMSEB2"] - rows["MMSEB1"]) - (rows["MMSES2"] - rows["MMSES1"])
    unilateral = (rows["MMSEU3"] - rows["MMSEU1"]) - sham
    rt = (rows["BUT1"] - rows["BUT3"]) - (rows["SUT1"] - rows["SUT3"])
    groups = {
        "all": np.ones(n, dtype=bool),
        "published_slow": slow,
        "published_normal": ~slow,
        "index_slow": band[1],
        "index_normal": ~band[1],
        "AD": ad,
    }
    group_stats = {}
    for key, idx in groups.items():
        group_stats[key] = {
            name: interval(x[idx])
            for name, x in [
                ("bilateral_change", active),
                ("sham_change", sham),
                ("paired", y),
                ("last_session_paired", near),
                ("unilateral_paired", unilateral),
                ("untrained_speed_ms", rt),
            ]
        }
        group_stats[key].update(
            faster=int((rt[idx] > 0).sum()),
            faster_and_mmse_gain=int(((rt[idx] > 0) & (y[idx] > 0)).sum()),
        )
    pred = {key: np.zeros(n) for key in ["zero", "pooled", "subgroup", "ridge"]}
    for variant in ["primary", "challenger"]:
        for step in (750, 1500, 3000):
            pred[f"{variant}_{step}"] = np.empty(n)
    for fold in range(4):
        test = (rows["id"] - 1) % 4 == fold
        train = ~test
        x = speed[1]
        z = (x - x[train].mean()) / x[train].std()
        pred["pooled"][test] = y[train].mean()
        slope = (z[train] @ (y[train] - y[train].mean())) / (z[train] @ z[train] + 4)
        pred["ridge"][test] = y[train].mean() + z[test] * slope
        for b in (False, True):
            pred["subgroup"][test & (band[1] == b)] = y[train & (band[1] == b)].mean()
        for variant in ("primary", "challenger"):
            means = []
            for seed in (22, 251):
                path = ROOT / "weights" / f"{variant}-{seed}-fold{fold}.npz"
                with np.load(path, allow_pickle=False) as weights:
                    if not np.array_equal(
                        weights["train_ids"], rows["id"][train]
                    ) or not np.array_equal(weights["test_ids"], rows["id"][test]):
                        raise ValueError(f"Fold membership differs for {path.name}")
                    if (
                        weights["draws"].shape != (2, 4096, 1)
                        or weights["center"] != y[train].mean()
                        or weights["scale"] != y[train].std()
                    ):
                        raise ValueError(
                            f"Invalid draw shape or training normalization at {path.name}"
                        )
                    check = (
                        weights["draws"].mean(axis=(1, 2), dtype=np.float64)
                        * weights["scale"]
                        + weights["center"]
                    )
                    np.testing.assert_array_equal(check, weights["means_3000"])
                    means.append([weights[f"means_{s}"] for s in (750, 1500, 3000)])
            for step, pair in zip(
                (750, 1500, 3000), np.mean(means, axis=0), strict=True
            ):
                pred[f"{variant}_{step}"][test] = pair[band[1, test].astype(int)]
    mae = {name: float(np.mean(np.abs(y - p))) for name, p in pred.items()}
    value = {}
    for cost in (0, 1, 2):
        offers = {name: p >= cost for name, p in pred.items()}
        offers.update(
            always=groups["all"], never=~groups["all"], single_visit_slow=band[1]
        )
        value[cost] = {
            k: {"offers": int(np.sum(v)), "value": float(np.mean(v * (y - cost)))}
            for k, v in offers.items()
        }
    base = ["zero", "pooled", "subgroup", "ridge"]
    primary = "primary_3000"
    error_gain = min(mae[k] for k in base) - mae[primary]
    value_gain = value[1][primary]["value"] - max(
        value[1][k]["value"] for k in [*base, "always", "never", "single_visit_slow"]
    )
    result = {
        "paired": group_stats,
        "slow_minus_normal": difference(y[slow], y[~slow]),
        "index_slow_minus_normal": difference(y[band[1]], y[~band[1]]),
        "visit_disagrees_with_published": dict(
            zip(
                ("bilateral", "unilateral", "sham"),
                [int(np.sum(s != slow)) for s in band],
                strict=True,
            )
        ),
        "any_visit_disagrees": int(np.any(band != slow, axis=0).sum()),
        "speed_mmse_spearman": float(stats.spearmanr(rt, y).statistic),
        "excluded_three_mean_to_null": float(-y.sum() / 3),
        "mae": mae,
        "policy": value,
        "mae_improvement": error_gain,
        "policy_improvement": value_gain,
        "advances": bool(min(error_gain, value_gain) >= 0.25),
    }
    report = io.StringIO(newline="")
    writer = csv.writer(report, lineterminator="\n")
    writer.writerow(
        [
            "id",
            "fold",
            "published_slow",
            "single_visit_slow",
            "observed_contrast",
            *pred,
        ]
    )
    for i, r in enumerate(rows):
        writer.writerow(
            [
                r["id"],
                (r["id"] - 1) % 4,
                int(slow[i]),
                int(band[1, i]),
                y[i],
                *[f"{values[i]:.8f}" for values in pred.values()],
            ]
        )
    return result, report.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = np.genfromtxt(
        ROOT / "pairs.csv", names=True, delimiter=",", dtype=None, encoding="utf-8"
    )
    result, predictions = summarize(rows)
    for file, content in [
        ("predictions.csv", predictions),
        ("results.json", json.dumps(result, indent=2, allow_nan=False) + "\n"),
    ]:
        if args.write:
            (ROOT / file).write_text(content)
        elif (ROOT / file).read_text() != content:
            raise ValueError(f"Mismatch in {file}")
    print(
        "Verified paired endpoints, training exclusions, held-person scores and decisions"
    )
