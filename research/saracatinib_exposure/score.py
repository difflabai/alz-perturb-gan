"""Score numerical forecasts, plasma selection and between-trial exposure scenarios."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from forecast import THRESHOLDS
from lxml import etree
from scipy.stats import binomtest
from source import HERE, save

PHASE2 = "https://pmc-oa-opendata.s3.amazonaws.com/PMC6646979.1/PMC6646979.1.xml"
DIGEST = "31e1ccbc33baa90bc9471db53e9c3861ef9a25e9f1efaa6d7eaabb607b90169d"


def phase2(cache):
    path = cache / "phase2.xml"
    if path.is_file():
        payload = path.read_bytes()
    else:
        with urlopen(PHASE2, timeout=45) as response:
            payload = response.read()
    if hashlib.sha256(payload).hexdigest() != DIGEST:
        raise ValueError("Phase II source changed")
    if not path.is_file():
        cache.mkdir(exist_ok=True, parents=True)
        path.write_bytes(payload)
    text = " ".join(
        " ".join("".join(el.itertext()).split())
        for el in etree.fromstring(payload).xpath("//body//p")
    )
    for phrase in [
        "Of the 78 participants",
        "15 (19.2%)",
        "36nM free",
        "30nM free",
        "13 participants had a week-52 lumbar puncture",
        "4.3 [2.5]nM",
    ]:
        assert phrase in text
    return {
        "active": 78,
        "escalated": 15,
        "plasma_mean": 36,
        "csf_n": 13,
        "csf_mean": 4.3,
        "csf_sd": 2.5,
    }


def merged(residual=False):
    patients = pd.read_csv(HERE / "participants.csv")
    forecasts = pd.read_csv(
        HERE / ("residual_forecasts.csv" if residual else "forecasts.csv"),
        dtype={"point": str, "fold": str},
    )
    held = forecasts[forecasts.fold != "all"].copy()
    held["point"] = held.point.astype(int)
    held = held.merge(
        patients[["point", "dose_mg", "free_plasma_nM", "csf_nM"]],
        on="point",
        validate="many_to_one",
    )
    assert np.array_equal(held.fold.astype(int), held.dose_mg)
    np.testing.assert_allclose(held.plasma, held.free_plasma_nM)
    held["error"] = held.predicted_csf - held.csf_nM
    return patients, forecasts, held


def scores(held):
    out = []
    decisions = []
    for method, g in held.groupby("method", sort=False):
        splits = {
            "all": g,
            **{str(k): v for k, v in g.groupby("dose_mg")},
            "inside": g[~g.outside_train],
            "outside": g[g.outside_train],
        }
        for key, d in splits.items():
            out.append(
                {
                    "method": method,
                    "test": key,
                    "n": len(d),
                    "mae_nM": d.error.abs().mean(),
                    "bias_nM": d.error.mean(),
                    "outside": d.outside_train.sum(),
                }
            )
        for threshold in THRESHOLDS:
            above = g.csf_nM >= threshold
            prediction = g.predicted_csf >= threshold
            decisions.append(
                {
                    "method": method,
                    "csf_threshold": threshold,
                    "measured_high": above.sum(),
                    "called_high": prediction.sum(),
                    "true_high": (prediction & above).sum(),
                    "false_high": (prediction & ~above).sum(),
                    "missed": (~prediction & above).sum(),
                    "brier": (
                        (g[f"p_ge_{threshold}"] - above.astype(float)) ** 2
                    ).mean(),
                }
            )
    return pd.DataFrame(out), pd.DataFrame(decisions)


def plasma_gate(patients):
    rows = []
    for cut in THRESHOLDS:
        for adjust in [-0.1, 0.0, 0.1]:
            positive = patients.csf_nM >= cut + adjust
            high = patients.free_plasma_nM >= 30
            for label, denom, correct in [
                ("sensitivity", positive, high),
                ("positive_predictive_value", high, positive),
                ("below_blood_target_reaching_CSF", ~high, positive),
            ]:
                k = int((correct & denom).sum())
                n = int(denom.sum())
                ci = binomtest(k, n).proportion_ci() if n else None
                rows.append(
                    {
                        "csf_threshold": cut,
                        "digitization_shift": adjust,
                        "fraction": label,
                        "numerator": k,
                        "denominator": n,
                        "estimate": k / n if n else np.nan,
                        "exact_lo": ci.low if ci else np.nan,
                        "exact_hi": ci.high if ci else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def scenarios(patients, forecasts, trial):
    rows = []
    later = forecasts[forecasts.fold == "all"]
    for r in later.itertuples():
        rows.append(
            {
                "scenario": r.point,
                "method": r.method,
                "predicted_csf": r.predicted_csf,
                "late_mean": trial["csf_mean"],
                "difference": r.predicted_csf - trial["csf_mean"],
            }
        )
    means = patients.groupby("dose_mg").csf_nM.mean()
    for name, frac in [
        ("100mg_only", 0.0),
        ("125mg_only", 1.0),
        ("treated_arm_escalation_fraction", trial["escalated"] / trial["active"]),
    ]:
        value = means[100] * (1 - frac) + means[125] * frac
        rows.append(
            {
                "scenario": name,
                "method": "dose_transfer",
                "predicted_csf": value,
                "late_mean": trial["csf_mean"],
                "difference": value - trial["csf_mean"],
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--residual", action="store_true")
    a = p.parse_args()
    prefix = "residual_" if a.residual else ""
    people, forecasts, held = merged(a.residual)
    scored, decision = scores(held)
    save(scored, prefix + "errors.csv", a.write)
    save(decision, prefix + "threshold_decisions.csv", a.write)
    save(plasma_gate(people), "blood_cutoff.csv", a.write)
    trial = phase2(a.cache)
    save(scenarios(people, forecasts, trial), prefix + "transfer.csv", a.write)
    counts = []
    for dose, g in people.groupby("dose_mg"):
        counts.append(
            {
                "dose_mg": dose,
                "n": len(g),
                "mean_plasma": g.free_plasma_nM.mean(),
                "mean_csf": g.csf_nM.mean(),
                **{f"csf_ge_{t}": (g.csf_nM >= t).sum() for t in THRESHOLDS},
            }
        )
    save(pd.DataFrame(counts), "dose_summary.csv", a.write)
