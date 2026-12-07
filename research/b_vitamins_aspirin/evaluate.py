"""Compare trial evidence, identify what is estimable and score frozen forecasts."""

import argparse
import json
from itertools import product
from math import sqrt
from statistics import NormalDist

import numpy as np
from statsmodels.stats.proportion import confint_proportions_2indep

from data import CONDITIONS, ENDPOINTS, ROOT, counts, record

Z = NormalDist().inv_cdf(0.975)


def contrast(events, n, sign):
    """Benefit is placebo minus vitamins for worsening, vitamins minus placebo for improvement."""
    p, t = (int(v) for v in events)
    np_, nt = (int(v) for v in n)
    interval = confint_proportions_2indep(p, np_, t, nt, method="newcomb")
    return {
        "benefit": sign * (p / np_ - t / nt),
        "interval_95": sorted(sign * v for v in interval),
    }


def risk_limits(events, rated, enrolled):
    """Event risk if every missing rating were event-free or were an event."""
    return np.column_stack((events, events + enrolled - rated)) / enrolled[:, None]


def diff_range(first, second):
    return [first[0] - second[1], first[1] - second[0]]


def pooled_effect(changes, enrolled, idx, sign):
    events = changes[:, :, idx]
    rated = changes.sum(axis=2)
    results = [contrast(events[:, s], rated[:, s], sign) for s in range(2)]
    missing = []
    for s, result in enumerate(results):
        risks = risk_limits(events[:, s], rated[:, s], enrolled[:, s])
        benefit = sorted(sign * x for x in diff_range(*risks))
        missing.append(benefit)
        result["missing_outcome_bounds"] = benefit
    risk = events / rated
    d = results[0]["benefit"] - results[1]["benefit"]
    margin = Z * sqrt(np.sum(risk * (1 - risk) / rated))
    return {
        "nonusers": results[0],
        "users": results[1],
        "nonuser_minus_user_benefit": d,
        "interaction_95_normal": [d - margin, d + margin],
        "interaction_missing_outcome_bounds": diff_range(*missing),
    }


def identified_final_counts(percentages, denominators):
    rows = []
    for row, n in zip(percentages, denominators, strict=True):
        counts = []
        for pct in row:
            candidates = [k for k in range(n + 1) if abs(100 * k / n - pct) < 0.05]
            if len(candidates) != 1:
                raise ValueError("Final Oxford CDR counts are ambiguous")
            counts.append(candidates[0])
        if sum(counts) != n:
            raise ValueError("Final Oxford CDR counts do not conserve ratings")
        rows.append(counts)
    return np.asarray(rows)


def pooled_oxford_limits(changes, hk_capacity, uk_capacity, idx, sign):
    """Partition each pooled stratum between the two trial sites using only known enrolment."""
    arm_ranges = []
    for arm in range(2):
        strata = []
        for s in range(2):
            total = int(changes[arm, s].sum())
            k = int(changes[arm, s, idx])
            minimum = max(0, total - hk_capacity[arm, s])
            maximum = min(total, uk_capacity[arm, s])
            if minimum < 1:
                raise ValueError("An Oxford stratum can be empty")
            risks = [
                e / n
                for n in range(minimum, maximum + 1)
                for e in (max(0, k - (total - n)), min(k, n))
            ]
            strata.append([min(risks), max(risks)])
        arm_ranges.append(strata)
    benefits = [
        sorted(sign * x for x in diff_range(arm_ranges[0][s], arm_ranges[1][s]))
        for s in range(2)
    ]
    return {
        "stratum_risk_by_arm": arm_ranges,
        "nonuser_benefit": benefits[0],
        "user_benefit": benefits[1],
        "interaction": diff_range(*benefits),
    }


def allocation_witnesses(changes, hk_rows, hk_capacity, uk_capacity, idx, sign):
    """Hold Hong Kong arm outcomes fixed and vary their split by aspirin, preserving all three categories."""
    extrema = []
    for arm in range(2):
        observed = hk_rows[arm]
        aspirin = changes[arm, 1]
        ranges = [
            range(min(int(x), int(y)) + 1)
            for x, y in zip(observed, aspirin, strict=True)
        ]
        examples = []
        for cell in product(*ranges):
            hk = np.asarray([observed - cell, cell])
            uk = changes[arm] - hk
            if (
                np.any(uk < 0)
                or np.any(hk.sum(1) > hk_capacity[arm])
                or np.any(uk.sum(1) > uk_capacity[arm])
                or np.any(uk.sum(1) == 0)
            ):
                continue
            risks = uk[:, idx] / uk.sum(1)
            examples.append((sign * (risks[0] - risks[1]), uk.tolist(), hk.tolist()))
        extrema.append((min(examples), max(examples)))
    out = {}
    for key, p, t in (
        ("minimum", extrema[0][0], extrema[1][1]),
        ("maximum", extrema[0][1], extrema[1][0]),
    ):
        out[key] = {
            "interaction": p[0] - t[0],
            "oxford": [p[1], t[1]],
            "hong_kong": [p[2], t[2]],
        }
    return out


def forecasts(endpoint):
    totals, events, _ = counts(endpoint)
    result = {
        "source_arm": events / totals,
        "source_pooled": np.full(2, events.sum() / totals.sum()),
    }
    for variant in ("primary", "challenger"):
        records = [
            json.loads(
                (ROOT / "fits" / f"{endpoint}-{variant}-{seed}.json").read_text()
            )
            for seed in (22, 251)
        ]
        if any(
            r["conditions"] != list(CONDITIONS)
            or r["draws"] != 4096
            or r["endpoint"] != endpoint
            for r in records
        ):
            raise ValueError("Mismatched frozen readout")
        result[variant] = np.mean([r["event_draws"] for r in records], axis=0) / 4096
    return result


def score_ranges(models, n, intervals, sign):
    """Linear risk scores and paired differences take extrema at count-box corners."""
    corners = np.asarray(list(product(*intervals)))
    scores = {
        name: (corners @ (1 - 2 * q) + n @ (q**2)) / sum(n)
        for name, q in models.items()
    }
    summary = {}
    for name, score in scores.items():
        summary[name] = {"brier": [min(score), max(score)]}
        for other in ("source_arm", "source_pooled"):
            gaps = score - scores[other]
            summary[name][f"minus_{other}"] = [min(gaps), max(gaps)]
    benefits = sign * (corners[:, 0] / n[0] - corners[:, 1] / n[1])
    return {
        "event_count_bounds": intervals.tolist(),
        "benefit_bounds": [min(benefits), max(benefits)],
        "scores": summary,
    }


def evaluate():
    sources = json.loads((ROOT / "comparisons.json").read_text())
    hk = json.loads((ROOT / "hong_kong.json").read_text())
    uk = sources["oxford"]
    pooled = sources["pooled"]
    changes, enrolled = np.array(pooled["changes"]), np.array(pooled["enrolled"])
    if not np.array_equal(changes.sum(1), pooled["table_2_totals"]):
        raise ValueError("Published pooled tables disagree")
    hk_n = np.asarray(hk["randomized"])
    aspirin = np.asarray(hk["baseline_aspirin"])
    hk_capacity = np.column_stack((hk_n - aspirin, aspirin))
    uk_capacity = enrolled - hk_capacity
    if (
        not np.array_equal(uk_capacity.sum(1), uk["started"])
        or uk_capacity[:, 1].sum() != 90
    ):
        raise ValueError("Baseline trial sizes disagree with pooled enrolment")
    n = np.array(uk["completed_cdr"])
    final = identified_final_counts(uk["final_cdr_percent"], n)
    max_zero = (
        np.array(uk["completed_visit"])
        - uk["baseline_cdr_at_least_half_among_completers"]
    )
    hk_rows = np.asarray(hk["counts"])
    extra = changes.sum((1, 2)) - hk_rows.sum(1) - n
    results = {
        "oxford_final_cdr_counts": final.tolist(),
        "extra_pooled_ratings": extra.tolist(),
        "oxford_normal_at_followup": contrast(final[:, 0], n, -1),
    }
    for endpoint in ENDPOINTS:
        idx = hk["categories"].index(endpoint)
        sign = 1 if endpoint == "worsened" else -1
        models = forecasts(endpoint)
        # A worsening into 0.5 requires a starting zero. Any ending at 1 could worsen.
        # Improvement into a zero requires a higher start except for at most max_zero.
        if endpoint == "worsened":
            independent = np.column_stack(
                (
                    np.zeros(2, dtype=int),
                    np.minimum(max_zero, final[:, 1]) + final[:, 2],
                )
            )
        else:
            independent = np.column_stack((np.maximum(0, final[:, 0] - max_zero), n))
        # Sensitivity only: all original changes survived harmonisation. Unplaced pooled records
        # can belong to either trial. They may carry any of the three outcome categories.
        residual = changes[:, :, idx].sum(1) - hk_rows[:, idx]
        nested = np.column_stack(
            (
                np.maximum(independent[:, 0], residual - extra),
                np.minimum(independent[:, 1], residual),
            )
        )
        if np.any(nested[:, 0] > nested[:, 1]):
            raise ValueError("Incompatible nested-count assumptions")
        results[endpoint] = {
            "hong_kong": contrast(hk_rows[:, idx], hk_rows.sum(1), sign),
            "pooled": pooled_effect(changes, enrolled, idx, sign),
            "oxford_pooled_site_bounds": pooled_oxford_limits(
                changes, hk_capacity, uk_capacity, idx, sign
            ),
            "example_partitions_if_hk_table_unchanged": allocation_witnesses(
                changes, hk_rows, hk_capacity, uk_capacity, idx, sign
            ),
            "forecasts": {name: q.tolist() for name, q in models.items()},
            "direct_oxford_outer_bounds": score_ranges(models, n, independent, sign),
            "nested_original_records_sensitivity": score_ranges(
                models, n, nested, sign
            ),
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    record(ROOT / "results.json", evaluate(), parser.parse_args().write)
