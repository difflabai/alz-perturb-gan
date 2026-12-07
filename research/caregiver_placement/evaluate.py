"""Separate placement types, bound competing events and test masked allocations."""

import argparse
import hashlib
import json
import sys
from math import comb, exp, fsum, log

from source import ARMS, ROOT, SOURCES, archive, histograms

sys.path.insert(0, str(ROOT.parent / "replication_priorities"))
from external_populations.evaluate import effect


def risk_difference(event, trial):
    c, a = (trial[arm] for arm in ARMS)
    n, m = a["randomized"], c["randomized"]
    return {
        "counseling_events": a[event],
        "control_events": c[event],
        "risk_difference": a[event] / n - c[event] / m,
        "newcombe_95ci": list(effect(a[event], n, c[event], m)),
    }


def minnesota(trial):
    c, a = (trial[arm] for arm in ARMS)
    for arm in (c, a):
        if arm["placed"] != arm["assisted_or_similar"] + arm["nursing_home"]:
            raise ValueError("Placement types differ from overall count")
    diffs = {
        out: risk_difference(out, trial)
        for out in ("placed", "assisted_or_similar", "nursing_home", "died_overall")
    }
    rows = []
    d = trial["died_without_placement_pooled"]
    for ai in range(d + 1):
        ci = d - ai
        if not all(
            0 <= row["died_overall"] - before <= row["placed"]
            and before <= row["randomized"] - row["placed"] - row["lost_after_baseline"]
            for row, before in ((a, ai), (c, ci))
        ):
            continue
        an = a["randomized"] - a["placed"] - ai
        cn = c["randomized"] - c["placed"] - ci
        diff = an / a["randomized"] - cn / c["randomized"]
        rows.append(
            {
                "counseling_deaths_first": ai,
                "control_deaths_first": ci,
                "counseling_neither": an,
                "control_neither": cn,
                "neither_event_difference": diff,
                "if_lost_control_had_an_event": diff
                + c["lost_after_baseline"] / c["randomized"],
            }
        )
    if not rows:
        raise ValueError("No death allocation satisfies the source")
    return {
        "marginal_differences": diffs,
        "assisted_fraction_of_crude_difference": diffs["assisted_or_similar"][
            "risk_difference"
        ]
        / diffs["placed"]["risk_difference"],
        "allocation_scenarios": rows,
        "recorded_neither_bounds": [
            min(r["neither_event_difference"] for r in rows),
            max(r["neither_event_difference"] for r in rows),
        ],
        "first_counseling_deaths_for_nonpositive_difference": next(
            (
                r["counseling_deaths_first"]
                for r in rows
                if r["neither_event_difference"] <= 0
            ),
            None,
        ),
    }


def source_odds(study, trial):
    data = histograms(trial)
    path = ROOT / "training" / f"{study}.json"
    archive(path, data)

    def odds(y, n):
        return (y + 0.5) / (n - y + 0.5)

    c, a = (data[arm] for arm in ARMS)

    def observed(row):
        return odds(row["died_before_placement"], row["without_recorded_placement"])

    output = {"equal_odds": 1.0, "observed_source_odds": observed(a) / observed(c)}
    specfile = ROOT.parent / "replication_priorities/inputs/formulation.json"
    spec = json.loads(specfile.read_text())
    for setting in spec["variants"]:
        hits = {arm: 0 for arm in ARMS}
        for seed in spec["seeds"]:
            fit = json.loads(
                (ROOT / "fits" / f"{study}-{setting}-{seed}.json").read_text()
            )
            counts = fit.pop("positive_draws")
            if set(counts) != set(ARMS) or any(
                type(v) is not int or not 0 <= v <= 4096 for v in counts.values()
            ):
                raise ValueError("Invalid draw counts")
            expected = {
                "source": study,
                "variant": setting,
                "seed": seed,
                "release": spec["release"],
                "formulation_sha256": hashlib.sha256(specfile.read_bytes()).hexdigest(),
                "training_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "draws_per_arm": 4096,
            }
            if fit != expected:
                raise ValueError("Forecast does not match source or formulation")
            for arm in ARMS:
                hits[arm] += counts[arm]
        n = 4096 * len(spec["seeds"])
        output[setting] = odds(hits["counseling"], n) / odds(hits["control"], n)
    return output


def predict(control_unplaced, counseling_unplaced, deaths_pooled, odds_ratio):
    """Conditional allocation with fixed group sizes and total recorded deaths."""
    low = max(0, deaths_pooled - control_unplaced)
    high = min(counseling_unplaced, deaths_pooled)
    if low > high or odds_ratio <= 0:
        raise ValueError("Infeasible allocation")
    logs = {
        k: log(comb(counseling_unplaced, k))
        + log(comb(control_unplaced, deaths_pooled - k))
        + k * log(odds_ratio)
        for k in range(low, high + 1)
    }
    peak = max(logs.values())
    scale = fsum(exp(v - peak) for v in logs.values())
    return {k: exp(v - peak) / scale for k, v in logs.items()}


def evaluate(studies):
    folds = {}
    for source, held in (SOURCES, SOURCES[::-1]):
        odds = source_odds(source, studies[source])
        c, a = (studies[held][arm] for arm in ARMS)
        pooled = sum(x["died_without_placement"] for x in (c, a))
        true = a["died_without_placement"]
        scores = {}
        for method, ratio in odds.items():
            mass = predict(
                c["randomized"] - c["placed"],
                a["randomized"] - a["placed"],
                pooled,
                ratio,
            )
            expected = fsum(k * p for k, p in mass.items())
            scores[method] = {
                "odds_ratio": ratio,
                "expected_counseling_deaths": expected,
                "absolute_error": abs(expected - true),
                "probability_of_observed_split": mass[true],
                "negative_log_score": -log(mass[true]),
            }
        folds[held] = {
            "training_study": source,
            "pooled_deaths_before_placement": pooled,
            "recorded_counseling_deaths": true,
            "scores": scores,
        }
    advance = all(
        fold["scores"]["primary"][score] < fold["scores"][baseline][score]
        for fold in folds.values()
        for score in ("absolute_error", "negative_log_score")
        for baseline in ("equal_odds", "observed_source_odds")
    )
    trial = studies["netherlands"]
    dutch = {
        arm: {
            **trial[arm],
            "neither": trial[arm]["randomized"]
            - trial[arm]["placed"]
            - trial[arm]["died_without_placement"],
        }
        for arm in ARMS
    }
    return {
        "minnesota": minnesota(studies["minnesota"]),
        "netherlands_neither_by_18_months": risk_difference("neither", dutch),
        "held_out_studies": folds,
        "advance_primary": advance,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    archive(
        ROOT / "results.json",
        evaluate(json.loads((ROOT / "studies.json").read_text())),
        args.write,
    )
