"""Score the participant holdout and quantify the clinical subgroup evidence."""

import argparse
import json
import math
from itertools import combinations
from statistics import NormalDist

import numpy as np
from scipy import stats
from study import ROOT, participants, record


def contrast(samples, weights):
    v = np.array([x.var(ddof=1) / len(x) for x in samples]) * np.square(weights)
    se = np.sqrt(v.sum())
    df = v.sum() ** 2 / sum(
        part**2 / (len(x) - 1) for x, part in zip(samples, v, strict=True)
    )
    effect = sum(x.mean() * w for x, w in zip(samples, weights, strict=True))
    margin = stats.t.ppf(0.975, df) * se
    return {
        "difference": effect,
        "welch_95": [effect - margin, effect + margin],
        "p_two_sided": 2 * stats.t.sf(abs(effect / se), df),
    }


def small_trial():
    rows = participants()
    preds = json.loads((ROOT / "forecasts.json").read_text())
    assert [p["row"] for p in preds] == [r["row"] for r in rows]
    y = np.array([r["drug"] - r["placebo"] for r in rows])
    g = np.array([r["epi"] for r in rows], dtype=bool)
    a, b = y[~g], y[g]
    by_group = {}
    for k, x, total in [("without", a, 21), ("with", b, 13)]:
        response = int((x > 0).sum())
        by_group[k] = {
            "n": len(x),
            "randomized": total,
            "mean": x.mean(),
            "median": np.median(x),
            "positive": response,
            "zero": int((x == 0).sum()),
            "any_gain_risk_bounds": [
                response / total,
                (response + total - len(x)) / total,
            ],
        }
    c = contrast([a, b], [-1, 1])
    lo = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        lo.append(y[g & keep].mean() - y[(~g) & keep].mean())
    c["omit_one_range"] = [min(lo), max(lo)]
    c["equal_variance_p"] = stats.ttest_ind(b, a, equal_var=True).pvalue
    # Exchangeability sensitivity for subgroup labels on the observed paired
    # differences. The EEG groups themselves were not randomized.
    threshold = abs(b.sum() * len(y) - y.sum() * len(b))
    extreme = sum(
        abs(sum(v) * len(y) - y.sum() * len(b)) >= threshold
        for v in combinations(y.tolist(), len(b))
    )
    c["permutation_p"] = float(extreme / math.comb(len(y), len(b)))
    bounds = [v["any_gain_risk_bounds"] for v in by_group.values()]
    c["randomized_responder_fraction_difference_bounds"] = [
        bounds[1][0] - bounds[0][1],
        bounds[1][1] - bounds[0][0],
    ]
    # Precision of a future two-sided interaction test under the same recruitment
    # and score availability as LEV-AD. This normal approximation uses pilot SDs.
    recruitment_variance = a.var(ddof=1) / (len(a) / 34) + b.var(ddof=1) / (len(b) / 34)
    c["illustrative_randomized_n_for_80pct_power"] = {
        str(frac): math.ceil(
            (stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) ** 2
            * recruitment_variance
            / (frac * c["difference"]) ** 2
        )
        for frac in (1.0, 0.5)
    }
    scores = {}
    for method in preds[0]["predictions"]:
        p = np.array(
            [[r["predictions"][method][k] for k in ["mean", "positive"]] for r in preds]
        )
        scores[method] = {
            "mae": np.abs(y - p[:, 0]).mean(),
            "brier": ((p[:, 1] - (y > 0)) ** 2).mean(),
        }
    passed = all(
        scores["primary"][m] < scores[t][m]
        for m in ("mae", "brier")
        for t in ("pooled", "subgroup", "shrink4")
    )
    return {"strata": by_group, "interaction": c, "scores": scores, "advance": passed}


def wilson(y, n):
    z = NormalDist().inv_cdf(0.975)
    p = y / n
    m = (y + z * z / 2) / (n + z * z)
    s = z * math.sqrt(n * p * (1 - p) + z * z / 4) / (n + z * z)
    return m - s, m + s


def risk(y0, n0, y1, n1):
    p0, p1 = y0 / n0, y1 / n1
    l0, u0 = wilson(y0, n0)
    l1, u1 = wilson(y1, n1)
    d = p1 - p0
    return [d - math.hypot(p1 - l1, u0 - p0), d + math.hypot(u1 - p1, p0 - l0)]


def long_trial():
    all_groups = json.loads((ROOT / "hope_scores.json").read_text())["figure_S2"]
    samples = {}
    groups = {}
    for g, arms in all_groups.items():
        x0, x1 = [
            np.repeat([float(k) for k in v["histogram"]], list(v["histogram"].values()))
            for v in arms.values()
        ]
        samples[g] = [x0, x1]
        n0, n1 = [v["assigned"] for v in arms.values()]
        m0, m1 = n0 - len(x0), n1 - len(x1)
        observed = contrast([x0, x1], [-1, 1])
        pooled_sd = np.sqrt(
            ((len(x0) - 1) * x0.var(ddof=1) + (len(x1) - 1) * x1.var(ddof=1))
            / (len(x0) + len(x1) - 2)
        )
        groups[g] = {
            "mean_difference": observed,
            "standardized_observed_difference": observed["difference"] / pooled_sd,
            "missing_drug_offset_to_erase_observed_difference": -observed["difference"]
            * n1
            / m1,
            "worsening": {},
        }
        for cut in (0.5, 1.0, 1.5, 2.0, 3.0):
            y0, y1 = int((x0 >= cut).sum()), int((x1 >= cut).sum())
            groups[g]["worsening"][str(cut)] = {
                "placebo": [y0, len(x0)],
                "drug": [y1, len(x1)],
                "drug_minus_placebo": y1 / len(x1) - y0 / len(x0),
                "newcombe_95": risk(y0, len(x0), y1, len(x1)),
                "randomized_bounds": [
                    y1 / n1 - (y0 + m0) / n0,
                    (y1 + m1) / n1 - y0 / n0,
                ],
            }
    groups["noncarrier_minus_carrier_interaction"] = contrast(
        samples["noncarrier"] + samples["carrier"], [-1, 1, 1, -1]
    )
    secondary = json.loads((ROOT / "hope_scores.json").read_text())["secondary_moments"]
    for name, endpoints in secondary.items():
        output = {}
        for e, arms in endpoints.items():
            drug, placebo = arms["drug"], arms["placebo"]
            d = drug["mean"] - placebo["mean"]
            pooled = np.sqrt(
                sum((v["n"] - 1) * v["sd"] ** 2 for v in arms.values())
                / (drug["n"] + placebo["n"] - 2)
            )
            test = stats.ttest_ind_from_stats(
                drug["mean"],
                drug["sd"],
                drug["n"],
                placebo["mean"],
                placebo["sd"],
                placebo["n"],
                equal_var=False,
            )
            parts = [v["sd"] ** 2 / v["n"] for v in (drug, placebo)]
            df = sum(parts) ** 2 / sum(
                x * x / (v["n"] - 1)
                for x, v in zip(parts, (drug, placebo), strict=True)
            )
            margin = stats.t.ppf(0.975, df) * np.sqrt(sum(parts))
            output[e] = {
                "drug_minus_placebo": d,
                "standardized": d / pooled,
                "welch_95": [d - margin, d + margin],
                "p": test.pvalue,
            }
        groups[name]["secondary"] = output
    return groups


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    record(
        "results.json",
        {"lev_ad": small_trial(), "hope4mci": long_trial()},
        p.parse_args().write,
    )
