"""Audit assay linkage and bound a serum screen given unlinked assay margins."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from score import GROUPS, read, values

ROOT = Path(__file__).resolve().parent


def check_ratios(cortex, serum, ratios, tolerance):
    concentrations, nc = np.unique(cortex, return_counts=True)
    levels, ns = np.unique(serum, return_counts=True)
    implied = 100 * concentrations[:, None] / levels
    unique = []
    multiple = 0
    for ratio in ratios:
        hits = np.argwhere(np.isclose(implied, ratio, rtol=tolerance, atol=0))
        if len(hits) == 1:
            unique.append(tuple(hits[0]))
        elif len(hits) > 1:
            multiple += 1
    brain_uses = Counter(c for c, s in unique)
    serum_uses = Counter(s for c, s in unique)
    feasible = sum(brain_uses[c] <= nc[c] and serum_uses[s] <= ns[s] for c, s in unique)
    return {
        "no_match": len(ratios) - len(unique) - multiple,
        "multiple": multiple,
        "unique_candidates": len(unique),
        "unique_within_multiplicity": int(feasible),
    }


def rate(low, total):
    ci = binomtest(low, total).proportion_ci(method="wilson")
    return {"low": low, "n": total, "wilson95": [ci.low, ci.high]}


def paired_counts(low, total, paired):
    return range(max(0, low - (total - paired)), min(low, paired) + 1)


def bounds(cortex, serum, paired):
    # The individual paired table is unknown. Enumerate every table allowed by
    # the two observed margins and the number of cases with a published ratio.
    rows = []
    for c in paired_counts(cortex["low"], cortex["n"], paired):
        for s in paired_counts(serum["low"], serum["n"], paired):
            for both in range(max(0, c + s - paired), min(c, s) + 1):
                rows.append(
                    (
                        c,
                        s,
                        both,
                        c - both,
                        c / paired,
                        both / s if s else np.nan,
                        both / c if c else np.nan,
                        both / s - c / paired if s else np.nan,
                    )
                )
    names = (
        "low_cortex",
        "low_serum",
        "both",
        "low_cortex_missed",
        "fraction_low_cortex",
        "yield_among_low_serum",
        "sensitivity",
        "yield_minus_paired_prevalence",
    )
    return {
        k: [float(np.nanmin(v)), float(np.nanmax(v))]
        for k, v in zip(names, np.array(rows).T, strict=True)
    }


def evaluate():
    panels = {k: read(k) for k in ("development", "serum", "ratio")}
    cutoffs = {
        k: float(np.quantile(values(panels[k], "NCI"), 0.25))
        for k in ("development", "serum")
    }
    result = {
        "cortex_cutoff_ng_g": cutoffs["development"],
        "serum_cutoff_ng_ml": cutoffs["serum"],
        "groups": {},
    }
    for g in GROUPS:
        c, s, r = (values(panels[k], g) for k in ("development", "serum", "ratio"))
        cr = rate(int(sum(c <= cutoffs["development"])), len(c))
        sr = rate(int(sum(s <= cutoffs["serum"])), len(s))
        result["groups"][g] = {
            "cortex": cr,
            "serum": sr,
            "reported_pairs": len(r),
            "cortex_mean_ng_g": float(c.mean()),
            "serum_mean_ng_ml": float(s.mean()),
            "ratio_matches": {
                str(t): check_ratios(c, s, r, t) for t in (1e-9, 1e-7, 1e-5)
            },
            "margin_only_bounds": bounds(cr, sr, len(r)),
        }
    result["blood_model_eligible"] = all(
        group["ratio_matches"]["1e-07"]["unique_within_multiplicity"]
        / group["reported_pairs"]
        >= 0.8
        for group in result["groups"].values()
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path = ROOT / "selection.json"
    content = json.dumps(evaluate(), indent=2, allow_nan=False) + "\n"
    if args.write:
        path.write_text(content)
    else:
        assert path.read_text() == content
