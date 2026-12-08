"""Extract treatment contrasts from PreventE4 and score only the locked forecasts."""

import argparse
import io
import re
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from lxml import etree
from PIL import Image

from source import PREVENT, fetch, read, save, word_tables

SUPP = "c09987147af6c3faeb239b1befaadff9bb2de8f621035ee5572449af89119065"
PUB = "2df0985b61563edeba4ed39a5c0a86b75dad27d36ea6c3b69dd49dc6df43c5bb"


def estimate(s):
    mean, lo, hi = re.findall(r"-?(?:\d+\.?\d*|\.\d+)", s)
    return mean, lo, hi


def record(outcome, group, arm, n, est):
    mean, lo, hi = estimate(est)
    return {
        "outcome": outcome,
        "group": group,
        "arm": arm,
        "n_any_visit": int(n),
        "mean": mean,
        "low": lo,
        "high": hi,
    }


def extract(tables):
    rows = []
    for j, name in [
        (4, "CSF DHA/AA"),
        (7, "Plasma DHA/AA"),
        (8, "RBC DHA/AA"),
        (9, "RBC omega-3 index"),
    ]:
        for n, group in [(3, "all"), (10, "carrier"), (13, "noncarrier")]:
            for i in (n, n + 1):
                vals = tables[j][i]
                rows.append(record(name, group, vals[0].lower(), vals[1], vals[2]))
    for j, start in ((5, 2), (5, 12), *((6, k) for k in range(2, 53, 10))):
        t = tables[j]
        for off, group in [(1, "all"), (6, "carrier"), (8, "noncarrier")]:
            for k in (off, off + 1):
                r = t[start + k]
                rows.append(record(t[start][0], group, r[1].lower(), r[2], r[-1]))
    return rows


def measure(rows, outcome, group="all", k="mean"):
    return {
        r["arm"]: float(r[k])
        for r in rows
        if (r["outcome"], r["group"]) == (outcome, group)
    }


def evaluate(rows):
    differences = {}
    for group in ("carrier", "noncarrier"):
        m = measure(rows, "CSF DHA/AA", group)
        differences[group] = m["dha"] - m["placebo"]
    n, c = differences["noncarrier"], differences["carrier"]
    out = []
    for r in read("locked_forecasts.csv"):
        k = r["carrier_over_noncarrier"]
        # Equal arms imply zero treatment effect without using the observed reference stratum.
        expected = float(k) * n if k else 0
        out.append(
            {
                "method": r["method"],
                "updates": r["updates"],
                "seed": r["seed"],
                "repeat": r["repeat"],
                "anchored_carrier": expected,
                "observed_carrier": c,
                "absolute_error": abs(expected - c),
                "predicted_ratio": k,
                "observed_ratio": c / n,
                "observed_normalized_interaction": 2 * (c - n) / (c + n),
            }
        )
    combined = []
    for matrix, published in [("csf", 0.27), ("plasma", 0.63)]:
        m = measure(rows, matrix.upper().replace("PLASMA", "Plasma") + " DHA/AA")
        target = m["dha"] - m["placebo"]
        group = {
            r["arm"]: r for r in read("lipid_forecasts.csv") if r["matrix"] == matrix
        }
        for key in (
            "ratio_change",
            "stable_aa_ratio_change",
            "published_pilot",
            "equal_arms",
        ):
            value = (
                published
                if key == "published_pilot"
                else 0
                if key == "equal_arms"
                else float(group["dha"][key]) - float(group["placebo"][key])
            )
            combined.append(
                {
                    "matrix": matrix,
                    "method": key,
                    "forecast": value,
                    "external": target,
                    "error": value - target,
                }
            )
    return out, combined


def half_effect_bound(rows):
    # For a single linear contrast, SD(sum w_i*x_i) <= sum |w_i|*SD(x_i).
    # Arm-specific Wald bounds therefore give conservative directional endpoints
    # even with unknown model covariances. Allow the last printed digit to vary.
    gr = {(r["group"], r["arm"]): r for r in rows if r["outcome"] == "CSF DHA/AA"}

    def outer(group, arm, key):
        v = Decimal(gr[group, arm][key])
        half = Decimal(5).scaleb(v.as_tuple().exponent - 1)
        return float(v - half if key == "low" else v + half)

    result = {}
    for g in ("carrier", "noncarrier"):
        result[g] = (
            outer(g, "dha", "low") - outer(g, "placebo", "high"),
            outer(g, "dha", "high") - outer(g, "placebo", "low"),
        )
    c0, c1 = result["carrier"]
    n0, n1 = result["noncarrier"]
    assert n0 > 0
    return [
        {
            "min_carrier_minus_half_noncarrier": c0 - 0.5 * n1,
            "max_carrier_minus_half_noncarrier": c1 - 0.5 * n0,
            "ratio_low": c0 / n1,
            "ratio_high": c1 / n0,
        }
    ]


def coverage(data, table):
    doc = etree.fromstring(ZipFile(io.BytesIO(data)).read("word/document.xml"))
    text = " ".join(doc.xpath('//*[local-name()="t"]/text()'))
    assert all(
        x in text
        for x in (
            "80 baseline measures",
            "58 6-month follow-up measures",
            "81 baseline measures",
            "61 6-month follow-up measures",
        )
    )
    out = []
    for i, (arm, any_n, b, f, n) in enumerate(
        [("dha", 86, 81, 61, 91), ("placebo", 81, 80, 58, 90)]
    ):
        assert int(table[3 + i][1]) == any_n
        out.append(
            {
                "arm": arm,
                "randomized_lp": n,
                "either_visit": any_n,
                "baseline": b,
                "month6": f,
                "both_visits": b + f - any_n,
            }
        )
    return out


def tipping():
    # Hypothesis only: completion equals observing a 24-month cognitive visit,
    # one death per arm occurs before that visit, and no score is defined for a death.
    missing = (182 - 1 - 116) / (182 - 1) + (183 - 1 - 109) / (183 - 1)
    return [
        {
            "observed_model_difference": 0.09,
            "target_difference": target,
            "shift_each_missing_group": (target - 0.09) / missing,
            "missing_per_survivor_sum": missing,
        }
        for target in (3, -3)
    ]


def boxplot(cache):
    data = fetch(
        PREVENT,
        "gr2.jpg",
        "f6b7fe559df19c61488e5583d43aec7dd61c3cee0b95d849f82995b56f75d37f",
        cache,
    )
    a = np.array(Image.open(io.BytesIO(data)).convert("RGB")).astype(int)
    assert a.shape == (296, 762, 3)
    # Image y coordinates increase downwards. Search narrow columns away from
    # the box border for its red face, and the aligned placebo whisker / outliers.
    out = []
    for group, xactive, xplacebo in [
        ("all", 265, 129),
        ("noncarrier", 551, 511),
        ("carrier", 696, 657),
    ]:
        face = a[95:205, xactive]
        red = (face[:, 0] > 160) & (face[:, 0] > face[:, 1] + 85)
        q1 = 95 + np.flatnonzero(red)[-1] + 1
        band = a[70:199, xplacebo - 3 : xplacebo + 4]
        dark = (band.mean(axis=2) < 145) | (
            (band[:, :, 0] > band[:, :, 1] + 75) & (band[:, :, 1] < 195)
        )
        # Center of the highest visible marking; its top affords the more conservative bound.
        top = 70 + np.where(dark)[0].min()
        margin = (top - q1) * 0.1 / 38
        out.append(
            {
                "group": group,
                "active_q1_y": q1,
                "placebo_max_y": top,
                "active_q1_approx": (205 - q1) * 0.1 / 38,
                "placebo_max_upper_approx": (205 - top) * 0.1 / 38,
                "gap_after_two_pixel_uncertainty_each": margin - 4 * 0.1 / 38,
            }
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data = fetch(PREVENT, "mmc1.docx", SUPP, args.cache)
    tables = word_tables(data)
    rows = extract(tables)
    forecasts, lipids = evaluate(rows)
    for name, arr in [
        ("prevent_outcomes", rows),
        ("forecast_errors", forecasts),
        ("pooled_lipid_errors", lipids),
        ("half_response", half_effect_bound(rows)),
        ("csf_coverage", coverage(data, tables[4])),
        ("cognitive_sensitivity", tipping()),
        ("boxplot_bounds", boxplot(args.cache)),
    ]:
        save(name + ".csv", arr, args.write)
