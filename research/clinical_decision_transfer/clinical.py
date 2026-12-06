"""Calculate direct randomized contrasts and sensitivity analyses for the decision."""

import csv
import itertools
import json
from math import hypot
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent


def counts(file):
    with (ROOT / file).open() as stream:
        return list(csv.DictReader(stream))


def difference(a, n, b, m):
    pa, pb = a / n, b / m
    la, ua = binomtest(a, n).proportion_ci(method="wilson")
    lb, ub = binomtest(b, m).proportion_ci(method="wilson")
    return [
        pa - pb,
        pa - pb - hypot(pa - la, ub - pb),
        pa - pb + hypot(ua - pa, pb - lb),
    ]


def run():
    design = json.loads((ROOT / "design.json").read_text())
    source = {
        (r["subgroup"], r["arm"]): (int(r["events"]), int(r["total"]))
        for r in counts("development.csv")
    }
    targets = {}
    for r in counts("evaluation.csv"):
        targets.setdefault(r["endpoint"], {})[r["subgroup"], r["arm"]] = (
            int(r["events"]),
            int(r["total"]),
        )
    direct = []
    for ep, table in targets.items():
        for g in design["stratum_sizes"]:
            for x, y in itertools.combinations(design["actions"], 2):
                a, b = x["name"], y["name"]
                # Later-listed option minus earlier-listed option on the event scale.
                point, lo, hi = difference(*table[g, b], *table[g, a])
                direct.append(
                    dict(
                        endpoint=ep,
                        subgroup=g,
                        arm=b,
                        comparison=a,
                        difference_per_1000=1000 * point,
                        lower95=1000 * lo,
                        upper95=1000 * hi,
                    )
                )
    with (ROOT / "direct_effects.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=direct[0], lineterminator="\n")
        w.writeheader()
        w.writerows(direct)
    practical = {}
    primary = targets["primary"]
    direction = design["orientation"]
    # Solve all pairwise inequalities in t for target net value = outcome - t * burden.
    intervals = []
    for g in design["stratum_sizes"]:
        for action in design["actions"]:
            low, high = 0.0, float("inf")
            for other in design["actions"]:
                if other == action:
                    continue
                a, n = primary[g, action["name"]]
                b, m = primary[g, other["name"]]
                delta = direction * (a / n - b / m)
                cost = action["burden"] - other["burden"]
                if cost > 0:
                    high = min(high, delta / cost)
                elif cost < 0:
                    low = max(low, delta / cost)
                elif delta < 0:
                    high = -1.0
            intervals.append(
                dict(
                    subgroup=g,
                    action=action["name"],
                    optimal_at_some_nonnegative_burden=low <= high,
                    lower=low if low <= high else None,
                    upper=high if low <= high and high != float("inf") else None,
                )
            )
    practical["observed_threshold_ranges"] = intervals
    later = {}
    for key, (at_end, n) in primary.items():
        at_first, initial_n = source[key]
        if initial_n != n or at_end < at_first:
            raise ValueError("Invalid cumulative diagnosis counts")
        later[key[1]] = (at_end - at_first, n)
    practical["new_documented_diagnoses_after_month12"] = later
    practical["later_donepezil_minus_placebo_per_1000"] = [
        1000 * v for v in difference(*later["donepezil"], *later["placebo"])
    ]
    (ROOT / "clinical_details.json").write_text(
        json.dumps(practical, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
