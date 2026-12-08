"""Score identified cohort outcomes and bound early/late underuse from class marginals."""

import argparse
from collections import defaultdict

import numpy as np
from scipy.optimize import linprog
from source import CLASSES, read, save


def overlap_bounds(rows, day, rounded):
    # Cell order within each class: neither low, late only, early only, both low.
    k = len(rows)
    all_mass = np.ones(k * 4)
    early = np.tile([0.0, 0.0, 1.0, 1.0], k)
    late = np.tile([0.0, 1.0, 0.0, 1.0], k)
    both = early * late
    matrix = []
    upper = []
    for i, r in enumerate(rows):
        group = np.zeros(k * 4)
        group[i * 4 : i * 4 + 4] = 1
        share = float(r["share_pct"]) / 100
        for sign in (-1, 1):
            matrix.append(sign * group)
            upper.append(sign * share + 0.0005 * rounded)
        for mask, p in [(early, float(r[day]) / 100), (late, float(r["month3"]) / 100)]:
            for sign in (-1, 1):
                matrix.append(group * (sign * (mask - p) - 0.005 * rounded))
                upper.append(0)

    def extreme(num, den, sgn):
        # Fractional linear objective via rescaling: den @ z=1; z=t*mass.
        a = np.column_stack([np.array(matrix), -np.array(upper)])
        eq = np.stack([np.r_[all_mass, -1], np.r_[den, 0]])
        sol = linprog(
            np.r_[sgn * num, 0],
            A_ub=a,
            b_ub=np.zeros(len(a)),
            A_eq=eq,
            b_eq=[0, 1],
            bounds=(0, None),
            method="highs",
        )
        assert sol.success, sol.message
        return sgn * sol.fun

    results = []
    for metric, num, den in [
        ("flag_fraction", early, all_mass),
        ("late_fraction", late, all_mass),
        ("sensitivity", both, late),
        ("ppv", both, early),
        ("late_low_among_unflagged", late - both, all_mass - early),
    ]:
        results.append(
            {
                "early": day,
                "allow_rounding": rounded,
                "metric": metric,
                "low": extreme(num, den, 1),
                "high": extreme(num, den, -1),
            }
        )
    return results


def assess():
    dev = read("development.csv")
    mix = np.array([float(r["share_pct"]) / 100 for r in dev])
    assert np.isclose(mix.sum(), 1)
    source = np.array([float(r["month3"]) / 100 for r in dev])
    heldout = read("validation_counts.csv")
    actual = sum(int(r["underuse"]) for r in heldout) / sum(
        int(r["n"]) for r in heldout
    )
    groups = defaultdict(dict)
    for row in read("forecasts.csv"):
        key = tuple(row[a] for a in ("method", "step", "seed", "repeat", "readout"))
        groups[key][row["class"]] = float(row["risk"])
    results = []
    for key, values in groups.items():
        risk = np.array([values[c] for c in CLASSES])
        flag = risk >= 0.5
        inferred = risk @ mix
        # Cohort mean transferred with the derivation mix; external class mix was not published.
        # This is the score for one constant prevalence prediction assigned to everyone.
        results.append(
            dict(zip(("method", "step", "seed", "repeat", "readout"), key, strict=True))
            | {
                "source_conditional_brier": mix
                @ (source * (1 - risk) ** 2 + (1 - source) * risk**2),
                "source_flag_fraction": mix @ flag,
                "source_model_ppv": ((mix * source) @ flag) / (mix @ flag),
                "source_model_sensitivity": ((mix * source) @ flag) / (mix @ source),
                "forecast_prevalence_fixed_mix": inferred,
                "external_observed_prevalence": actual,
                "external_prevalence_error": inferred - actual,
                "external_constant_brier": actual * (1 - inferred) ** 2
                + (1 - actual) * inferred**2,
            }
        )
    bound_rows = [
        r
        for day in ("night3", "night7", "night14", "month1")
        for rounded in (0, 1)
        for r in overlap_bounds(dev, day, rounded)
    ]
    return results, bound_rows


def mci():
    # All possible patient cross-tabs conditional on the published marginal counts only.
    rows = []
    for both_low in range(18):
        early_low = 17
        late_low = 21
        n = 55
        rows.append(
            {
                "both_low": both_low,
                "early_low_later_adherent": early_low - both_low,
                "early_adherent_later_low": late_low - both_low,
                "both_adherent": n - early_low - late_low + both_low,
                "sensitivity": both_low / late_low,
                "ppv": both_low / early_low,
            }
        )
    return rows


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--write", action="store_true")
    write = a.parse_args().write
    metrics, bounds = assess()
    for name, data in [
        ("scores.csv", metrics),
        ("early_flags.csv", bounds),
        ("mci_transitions.csv", mci()),
    ]:
        save(name, data, write)
