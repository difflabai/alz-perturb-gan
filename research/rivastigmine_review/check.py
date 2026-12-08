"""Reconcile the functional scale, check discordant patients and read randomized dose outcomes."""

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from data import HERE, screening, selected, table
from scipy.stats import t

TRIAL = "NCT00506415"


def randomized(cache):
    path = cache / "optima.json"
    if not path.exists():
        with urlopen(
            f"https://clinicaltrials.gov/api/v2/studies/{TRIAL}", timeout=30
        ) as r:
            body = r.read()
        record = json.loads(body)
        assert record["protocolSection"]["identificationModule"]["nctId"] == TRIAL
        path.write_bytes(body)
    record = json.loads(path.read_bytes())
    assert record["protocolSection"]["identificationModule"]["nctId"] == TRIAL
    results = record["resultsSection"]
    rows = []
    for measure, phrase in [
        ("ADCS-IADL change", "ADCS-IADL) Subscale Score From Baseline to Week 48"),
        ("ADAS-cog change", "ADAS-Cog) Subscale at Week 48"),
    ]:
        (outcome,) = [
            m
            for m in results["outcomeMeasuresModule"]["outcomeMeasures"]
            if phrase in m["title"]
        ]
        den = {m["groupId"]: int(m["value"]) for m in outcome["denoms"][0]["counts"]}
        obs = {
            m["groupId"]: m
            for m in outcome["classes"][0]["categories"][0]["measurements"]
        }
        vals = []
        for area in [10, 15]:
            (group,) = [
                g["id"]
                for g in outcome["groups"]
                if g["title"] == f"Double Blind: Rivastigmine ({area} cm^2)"
            ]
            vals.append(
                (den[group], float(obs[group]["value"]), float(obs[group]["spread"]))
            )
        (n0, v0, s0), (n1, v1, s1) = vals
        variance = np.array([s0**2 / n0, s1**2 / n1])
        df = variance.sum() ** 2 / (variance**2 / [n0 - 1, n1 - 1]).sum()
        margin = t.ppf(0.975, df) * np.sqrt(variance.sum())
        rows.append(
            (
                measure,
                "points",
                n0,
                v0,
                n1,
                v1,
                v1 - v0,
                v1 - v0 - margin,
                v1 - v0 + margin,
            )
        )
    events = results["adverseEventsModule"]
    for term in ["Nausea", "Vomiting", "Weight decreased"]:
        (event,) = [e for e in events["otherEvents"] if e["term"] == term]
        rates = []
        for area in [10, 15]:
            (group,) = [
                g["id"]
                for g in events["eventGroups"]
                if g["title"] == f"Double Blind: Rivastigmine ({area} cm^2)"
            ]
            (stat,) = [s for s in event["stats"] if s["groupId"] == group]
            rates.append((stat["numAtRisk"], stat["numAffected"]))
        (n0, v0), (n1, v1) = rates
        rows.append(
            (
                term,
                "people affected",
                n0,
                v0,
                n1,
                v1,
                100 * (v1 / n1 - v0 / n0),
                np.nan,
                np.nan,
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "outcome",
            "arm_value_unit",
            "standard_n",
            "standard_value",
            "higher_n",
            "higher_value",
            "higher_minus_standard_points_or_pp",
            "unadjusted_lower",
            "unadjusted_upper",
        ],
    )


def check(cache, write):
    people = screening(cache)
    frame = selected(
        cache,
        [
            "ADCSADL",
            "ADCSADL_A",
            "CGANPI",
            "CGANPI_A",
            "CDRSB",
            "CDRSB_A",
            "CDRSB_B",
            "MiniZarit",
            "MiniZarit_A",
            "MiniZarit_B",
        ],
        set(people.index),
    )
    rows = []
    for group, d in frame.groupby(people.mri):
        for col, table_label in [
            ("ADCSADL", "CGA-NPI"),
            ("CGANPI", "CDR-SB"),
            ("CDRSB", "ADCS-ADL"),
        ]:
            diff = d[col + "_A"] - d[col]
            rows.append(
                {
                    "mri": group,
                    "workbook": col,
                    "matching_table2_row": table_label,
                    "baseline_mean": d[col].mean(),
                    "change_mean": diff.mean(),
                    "change_sd": diff.std(),
                }
            )
    table("scale_check.csv", rows, write)
    measured = pd.read_csv(HERE / "measured_followup.csv").set_index("workbook_row")
    np.testing.assert_array_equal(measured.adl_change, frame.ADCSADL_A - frame.ADCSADL)
    group = measured.query("mri==2 and mmse_change>=0 and adl_change<=-3").copy()
    for key, new in [
        ("MiniZarit", "carer_burden_change"),
        ("CDRSB", "cdr_boxes_change"),
    ]:
        changes = frame[key + "_A"] - frame[key]
        np.testing.assert_allclose(changes, frame[key + "_B"])
        group[new] = changes.loc[group.index]
    table(
        "stable_cognition_losses.csv",
        group[
            ["mmse_change", "adl_change", "carer_burden_change", "cdr_boxes_change"]
        ].reset_index(),
        write,
    )
    event_fields = [
        "Adverse event  A",
        "Adverse event  B",
        "Adverse event C",
        "Adverse event D",
    ]
    events = selected(cache, event_fields, set(people.index)).apply(
        lambda col: col.fillna("").astype(str).str.strip().str.lower()
    )
    terms = {
        "Itch": ["itching"],
        "Rash": ["rash", "발진"],
        "Naus": ["nausea"],
        "Vomi": ["vomiting"],
    }
    audit = pd.read_csv(HERE / "adverse_events.csv")
    for i, record in audit.iterrows():
        field = record.workbook_flag
        labels = events.isin(terms[field]).any(axis=1)
        group = measured[measured.mri == record.mri]
        present = labels.loc[group.index]
        audit.loc[i, "event_text_people"] = int(present.sum())
        audit.loc[i, "flag_text_disagreements"] = int((present != group[field]).sum())
    table("safety_text_check.csv", audit, write)
    table("randomized_dose.csv", randomized(cache), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    check(a.cache, a.write)
