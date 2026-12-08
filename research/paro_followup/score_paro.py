"""Score the archived priorities on reserved week-10 visits and audit observed trajectories."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_paro import PRIMARY, SIMPLE, weights_at_cutoff
from paro_data import ARMS, HERE, frame, save

SCALES = {"MMSE": (0, 30), "GDS": (0, 15), "UCLA": (20, 80), "WEM": (14, 70)}


def trajectories(cache, write):
    cols = [f"{s}T{v}" for s in SCALES for v in (1, 2, 3)]
    d = frame(cache, ["Age", *cols])
    rows, patterns = [], []
    for arm, code in ARMS.items():
        part = d[d.Group == code]
        for setting, g in [("all", part), *part.groupby("Setting")]:
            gain = g.MMSET2 - g.MMSET1
            follow = g.MMSET3 - g.MMSET1
            loss = g.MMSET2 - g.MMSET3
            patterns.append(
                {
                    "arm": arm,
                    "setting": setting,
                    "n": len(g),
                    "age_under_65": (g.Age < 65).sum(),
                    "early_gain_ge2": (gain >= 2).sum(),
                    "early_gainers_still_ge2": ((gain >= 2) & (follow >= 2)).sum(),
                    "early_gainers_back_to_baseline_or_lower": (
                        (gain >= 2) & (follow <= 0)
                    ).sum(),
                    "new_late_gain_ge2": ((gain < 2) & (follow >= 2)).sum(),
                    "late_gain_ge2": (follow >= 2).sum(),
                    "fall_from_week6_ge1": (loss >= 1).sum(),
                    "fall_from_week6_ge2": (loss >= 2).sum(),
                    "fall_from_week6_ge3": (loss >= 3).sum(),
                    "late_below_baseline_ge2": (follow <= -2).sum(),
                }
            )
            for scale, (lo, hi) in SCALES.items():
                x = g[[f"{scale}T{v}" for v in (1, 2, 3)]]
                rows.append(
                    {
                        "arm": arm,
                        "setting": setting,
                        "scale": scale,
                        "n": len(g),
                        "baseline": x.iloc[:, 0].mean(),
                        "week6": x.iloc[:, 1].mean(),
                        "week10": x.iloc[:, 2].mean(),
                        "week6_minus_baseline": (x.iloc[:, 1] - x.iloc[:, 0]).mean(),
                        "week10_minus_baseline": (x.iloc[:, 2] - x.iloc[:, 0]).mean(),
                        "week10_minus_week6": (x.iloc[:, 2] - x.iloc[:, 1]).mean(),
                        "values_outside_instrument_range": int(
                            ((x < lo) | (x > hi)).sum().sum()
                        ),
                    }
                )
    save(pd.DataFrame(rows), "trajectories.csv", write)
    save(pd.DataFrame(patterns), "gain_retention.csv", write)


def paired_counts(scores, events, rng):
    n = len(events)
    indices = rng.integers(n, size=(5000, n))
    draws = {}
    for method, rank in scores.items():
        samples = np.round(rank[indices], 12)
        k = n // 3
        edge = np.partition(samples, n - k, axis=1)[:, [-k]]
        better, tied = samples > edge, samples == edge
        fraction = (k - better.sum(axis=1)) / tied.sum(axis=1)
        target = events[indices]
        draws[method] = (target * better).sum(axis=1) + fraction * (target * tied).sum(
            axis=1
        )
    return draws


def evaluate(cache, write):
    forecasts = pd.read_csv(HERE / "forecasts.csv", float_precision="round_trip")
    results, pairs = [], []
    for (source, held), group in forecasts.groupby(["source", "held"], sort=False):
        actual = frame(cache, ["MMSET1", "MMSET2", "MMSET3"], held, held=True)
        ids = actual.index
        observed = actual.MMSET3.to_numpy()
        change = observed - actual.MMSET2.to_numpy()
        event = change <= -2
        ranks, found = {}, {}
        for method, d in group.groupby("method", sort=False):
            d = d.set_index("ID").loc[ids]
            assert not d.index.duplicated().any()
            rank = d.rank_score.to_numpy()
            n = len(actual)
            w = weights_at_cutoff(rank, n // 3)
            np.testing.assert_allclose(w, d.priority)
            hits = w @ event
            ranks[method], found[method] = rank, hits
            results.append(
                {
                    "source": source,
                    "held": held,
                    "method": method,
                    "n": n,
                    "slots": n // 3,
                    "events": event.sum(),
                    "found": hits,
                    "missed": event.sum() - hits,
                    "mae": np.abs(d.expected_mmse - observed).mean(),
                    "brier": ((d.risk - event) ** 2).mean(),
                    "mean_predicted_risk": d.risk.mean(),
                    "observed_risk": event.mean(),
                    "found_drop_ge1": w @ (change <= -1),
                    "found_drop_ge3": w @ (change <= -3),
                }
            )
        draws = paired_counts(
            {k: ranks[k] for k in [PRIMARY, *SIMPLE]},
            event,
            np.random.default_rng(7241),
        )
        for method in SIMPLE:
            lo, hi = np.quantile(draws[PRIMARY] - draws[method], [0.025, 0.975])
            pairs.append(
                {
                    "source": source,
                    "held": held,
                    "comparator": method,
                    "extra_found": found[PRIMARY] - found[method],
                    "lower": lo,
                    "upper": hi,
                }
            )
    save(pd.DataFrame(results), "held_results.csv", write)
    save(pd.DataFrame(pairs), "paired_yields.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    evaluate(args.cache, args.write)
    trajectories(args.cache, args.write)
