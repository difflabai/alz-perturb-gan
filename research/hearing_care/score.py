"""Replay frozen hearing-care forecasts against measured and partially reported outcomes."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

from bounds import count_bounds, pilot_waitlist

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def forecasts():
    source = read("development")
    n = np.array(source["assessed"])
    y = np.array(source["events"])
    p = {
        "raw": y / n,
        "jeffreys": (y + 0.5) / (n + 1),
        "pooled": np.full(2, y.sum() / n.sum()),
    }
    digest = hashlib.sha256((ROOT / "development.json").read_bytes()).hexdigest()
    checkpoints = {}
    for name in ("primary", "challenger"):
        runs = []
        for seed in (22, 251):
            with np.load(
                ROOT / "weights" / f"{name}-{seed}.npz", allow_pickle=False
            ) as archive:
                if str(archive["source_sha256"]) != digest:
                    raise ValueError("Wrong training input")
                draws = archive["draws"]
                if draws.shape != (2, 4096, 1) or not np.isfinite(draws).all():
                    raise ValueError("Invalid draws")
                runs.append(
                    [
                        archive["risk_750"],
                        archive["risk_1500"],
                        (draws > 0).mean(axis=(1, 2)),
                    ]
                )
        curve = np.mean(runs, axis=0)
        checkpoints[name] = curve.tolist()
        p[name] = curve[-1]
    return p, checkpoints


def brier(n, y, p):
    n, y = np.array(n), np.array(y)
    return np.sum((n - y) * p**2 + y * (1 - p) ** 2) / n.sum()


def score_range(n, limits, p):
    # Both the score and paired score differences are affine functions of the event counts.
    corners = list(product(*limits))
    out = {}
    for name, q in p.items():
        loss = [brier(n, c, q) for c in corners]
        delta = [brier(n, c, p["primary"]) - brier(n, c, q) for c in corners]
        absolute_error = []
        for i, (low, high) in enumerate(limits):
            # Integer counts, including the nearest point if the prediction falls inside the range.
            ks = np.arange(low, high + 1)
            err = 100 * abs(q[i] - ks / n[i])
            absolute_error.append([err.min(), err.max()])
        out[name] = {
            "brier_range": [min(loss), max(loss)],
            "primary_minus_method_range": [min(delta), max(delta)],
            "arm_abs_error_per_100": absolute_error,
        }
    return out


def all_assigned_bounds(randomized, assessed, low, high):
    n = np.array(randomized)
    lower = np.array(low) / n
    upper = (np.array(high) + n - np.array(assessed)) / n
    return {
        "risk_low": lower.tolist(),
        "risk_high": upper.tolist(),
        "hearing_minus_control": [lower[0] - upper[1], upper[0] - lower[1]],
    }


def analyze():
    ext = read("external")
    p, curves = forecasts()
    results = {"forecast": {k: v.tolist() for k, v in p.items()}, "curves": curves}
    for visit, row in ext["achieve"]["visits"].items():
        n, y = row["assessed"], row["events"]
        results[visit] = {
            "scores": score_range(n, [(k, k) for k in y], p),
            "all_assigned": all_assigned_bounds(ext["achieve"]["randomized"], n, y, y),
        }
    # Counts are nested within the same analytic arm. Missing visits may overlap arbitrarily.
    baseline_n = np.array(ext["achieve"]["baseline_assessed"])
    baseline_high = np.array(ext["achieve"]["baseline_events"])
    early = read("development")
    early_low = np.subtract(early["assessed"], early["events"])
    late = ext["achieve"]["visits"]["year_3"]
    late_high = np.array(late["events"])
    late_low = np.subtract(late["assessed"], late_high)

    def overlap_bounds(a, b):
        return np.stack(
            (np.maximum(a + b - baseline_n, 0), np.minimum(a, b)), axis=1
        ).tolist()

    results["documented_transitions"] = {
        "early_low_late_high": overlap_bounds(early_low, late_high),
        "baseline_high_late_low": overlap_bounds(baseline_high, late_low),
        "late_high_without_documented_early_high_at_least": np.maximum(
            late_high - early["events"], 0
        ).tolist(),
    }
    pilot = ext["pilot"]
    immediate = np.array(pilot["immediate"])
    before, change = immediate.T
    after = before + change
    n_hearing = int(sum(after >= 10))
    delayed = pilot["delayed"]
    possible = pilot_waitlist(
        [r[0] for r in delayed],
        pilot["waitlist_three_month_quartiles"],
        *pilot["waitlist_three_month_change_mean_sd"],
    )
    results["pilot"] = {
        "hearing_events": n_hearing,
        "improved": int(sum(change < 0)),
        "improved_with_residual": int(sum((after >= 10) & (change < 0))),
        "delayed_post_treatment_events": sum(sum(row) >= 10 for row in delayed),
        "possible_untreated": possible,
    }
    for assumption, events in possible.items():
        results["pilot"][assumption] = score_range(
            [len(immediate), len(delayed)],
            [(n_hearing, n_hearing), (min(events), max(events))],
            p,
        )
    hears = ext["hears"]
    for scope in ("moments", "with_boxplot"):
        ranges = []
        for i, n in enumerate(hears["assessed"]):
            q = hears["quartiles"][i] if scope == "with_boxplot" else None
            ranges.append(count_bounds(n, hears["mean"][i], hears["sd"][i], q))
        limits = [(r["low"], r["high"]) for r in ranges]
        results[scope] = {
            "event_counts": ranges,
            "scores": score_range(hears["assessed"], limits, p),
            "all_assigned": all_assigned_bounds(
                hears["randomized"],
                hears["assessed"],
                [a for a, b in limits],
                [b for a, b in limits],
            ),
        }
    # Witnesses match both common quantile conventions as well as the drawn whiskers.
    examples = []
    for pair in read("compatible_examples")["hearing_then_control"]:
        event_counts = []
        for i, hist in enumerate(pair):
            values = np.repeat(np.arange(0, 41, 2), hist)
            assert len(values) == hears["assessed"][i]
            assert round(np.mean(values), 1) == hears["mean"][i]
            assert round(np.std(values, ddof=1), 1) == hears["sd"][i]
            for rule in ("linear", "averaged_inverted_cdf"):
                np.testing.assert_array_equal(
                    np.quantile(values, [0.25, 0.5, 0.75], method=rule),
                    hears["quartiles"][i],
                )
            assert [min(values), max(values)] == [[0, 34], [2, 40]][i]
            event_counts.append(int(sum(values >= 10)))
        examples.append(
            {
                "events": event_counts,
                "primary_minus_raw": brier(
                    hears["assessed"], event_counts, p["primary"]
                )
                - brier(hears["assessed"], event_counts, p["raw"]),
            }
        )
    results["compatible_examples"] = examples
    final_pass = all(
        v["primary_minus_method_range"][1] <= -0.005
        for k, v in results["year_3"]["scores"].items()
        if k != "primary"
    )
    independent = (
        results["with_boxplot"]["scores"]["raw"]["primary_minus_method_range"][1]
        <= -0.005
    )
    results["advance_primary"] = bool(final_pass and independent)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path = ROOT / "results.json"
    output = json.dumps(analyze(), indent=2, allow_nan=False) + "\n"
    if args.write:
        path.write_text(output)
    elif output != path.read_text():
        raise ValueError("Archive differs from recomputed forecasts or scores")
    print("Replayed four archives, three later visits and both Baltimore trials.")
