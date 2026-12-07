"""Compare published crude randomized arm contrasts across similar follow-up periods."""

import argparse
import sys
from math import exp, log, sqrt
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from evaluate import observed_difference, read_trial


def log_ratio_and_variance(trial):
    (c, n), (a, m) = trial
    if min(a, c) <= 0:
        raise ValueError("Log risk ratios require nonzero observed events")
    return log((a / m) / (c / n)), 1 / a - 1 / m + 1 / c - 1 / n


def compare(source, external):
    earlier, v1 = log_ratio_and_variance(source)
    later, v2 = log_ratio_and_variance(external)
    delta = later - earlier
    margin = NormalDist().inv_cdf(0.975) * sqrt(v1 + v2)
    return exp(delta), exp(delta - margin), exp(delta + margin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "external", type=Path, help="External trial counts, relative to this script"
    )
    args = parser.parse_args()
    source = read_trial(ROOT.parent / "source.csv")
    target = read_trial(ROOT / args.external)
    estimate, low, high = compare(source, target)
    diff, lo, hi = observed_difference(*target)
    print(
        f"Ratio of crude risk ratios (external/source): {estimate:.3f} ({low:.3f}, {high:.3f})"
    )
    print(
        f"External crude risk difference per 1,000: {1000 * diff:.2f} ({1000 * lo:.2f}, {1000 * hi:.2f})"
    )


if __name__ == "__main__":
    main()
