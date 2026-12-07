"""Use annual risk sets to bound the plug-in Greenwood variance of a restricted mean."""

import argparse
import json
from statistics import NormalDist

from data import ARMS, ROOT, TRIALS, record


def maximum_variance(group, years):
    # For a block with D failures and E still at risk at its end, Greenwood's
    # sum is largest if all censoring occurs first: 1/E − 1/(E+D).
    variance = 0.0
    for j in range(years):
        end = group["at_risk"][j + 1]
        events = group["first_diagnoses"][j]
        start = group["at_risk"][j]
        if end <= 0 or events + end > start:
            raise ValueError("Incompatible risk set or event count")
        remaining = (years - j) * 365.25
        variance += remaining**2 * events / (end * (end + events))
    return variance


def sensitivity():
    curves = json.loads((ROOT / "curves.json").read_text())
    results = {}
    for trial in TRIALS:
        groups = json.loads((ROOT / "sources" / f"{trial}.json").read_text())["arms"]
        out = {}
        for horizon in (48, 60):
            var = sum(maximum_variance(groups[a], horizon // 12) for a in ARMS)
            se = var**0.5
            margin = NormalDist().inv_cdf(0.975) * se
            lo, _, hi = curves[trial]["months"][str(horizon)]["drug_minus_placebo_days"]
            out[str(horizon)] = {
                "greenwood_se_upper_days": se,
                "normal_and_reading_envelope_days": [lo - margin, hi + margin],
            }
        results[trial] = out
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    record(ROOT / "uncertainty.json", sensitivity(), p.parse_args().write)
