"""Quantify observed event frequencies and bound incomplete or unlinked counts."""

import csv
import sys
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "local_risk"))
from calibrate import observed_effect


def arm(r, role):
    total, observed, events, excluded = [
        int(r[f"{role}_{field}"])
        for field in ("total", "observed", "events", "exclusions")
    ]
    if not (
        0 < observed <= total and 0 <= events <= observed and 0 <= excluded <= total
    ):
        raise ValueError("Invalid participant counts")
    # Events are observed in the assessed subset. Exclusions are known across the full arm.
    lower = max(0, events - excluded)
    upper = min(total - excluded, events + total - observed)
    return total, observed, events, lower, upper


# Simultaneous 97.5% exact binomial intervals for the two true arm risks.
def exact(events, total):
    return binomtest(events, total).proportion_ci(confidence_level=0.975)


def run():
    rows = []
    with (ROOT / "counts.csv").open() as stream:
        for r in csv.DictReader(stream):
            n, assessed, k, lo, hi = arm(r, "active")
            m, control_assessed, c, clo, chi = arm(r, "control")
            observed = observed_effect(k, assessed, c, control_assessed)

            rows.append(
                {
                    "endpoint": r["endpoint"],
                    "observed_marginal_difference": observed["difference"],
                    "marginal_lower95": observed["lower95"],
                    "marginal_upper95": observed["upper95"],
                    "active_target_count_lower": lo,
                    "active_target_count_upper": hi,
                    "control_target_count_lower": clo,
                    "control_target_count_upper": chi,
                    "sample_difference_lower": lo / n - chi / m,
                    "sample_difference_upper": hi / n - clo / m,
                    "conservative_lower95": exact(lo, n).low - exact(chi, m).high,
                    "conservative_upper95": exact(hi, n).high - exact(clo, m).low,
                }
            )
    with (ROOT / "count_results.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run()
