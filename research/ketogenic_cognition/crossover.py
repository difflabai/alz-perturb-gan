"""Recompute the randomized trial's period contrasts from Table 2 group summaries."""

import argparse
import hashlib
import re
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
from diet import table
from scipy.stats import t

ARTICLE = "PMC7901512"
SHA = "087dda64801720cec4a401c42ef1c32aeb27be0c05bac07f60be59f5383f1d37"


def numbers(value):
    text = value.replace("−", "-").replace(" ", "").split("(")[0]
    return list(map(float, text.split("±")))


def article(cache, pmc, digest):
    path = cache / f"{pmc}.xml"
    if path.exists():
        payload = path.read_bytes()
    else:
        with urlopen(
            f"https://pmc-oa-opendata.s3.amazonaws.com/{pmc}.1/{pmc}.1.xml",
            timeout=30,
        ) as r:
            payload = r.read()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Trial XML changed")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return ET.fromstring(payload)


def compute(cache, write):
    root = article(cache, ARTICLE, SHA)
    rows = []

    def fields(row):
        return [" ".join("".join(c.itertext()).split()) for c in row]

    for key in ["Tab2", "Tab3", "Tab4"]:
        tr = root.find(f".//table-wrap[@id='{key}']").findall(".//tr")
        labels = fields(tr[1])
        ns = [int(re.search(r"n\s*=\s*(\d+)", lab)[1]) for lab in labels]
        for row in tr[2:]:
            s = fields(row)
            if len(s) == 1:
                label = s[0]
            elif s[0] == "Baseline":
                paired, sd = numbers(s[-1])
            elif s[0] == "Change at week 12":
                changes = np.array([numbers(v) for v in s[1:]])
                means = changes[:, 0]
                # Treatment-minus-usual within sequence uses both periods.
                first = means[0] - means[1]
                first_var = changes[:2, 1] ** 2 / np.array(ns[:2])
                se = first_var.sum() ** 0.5
                df = (
                    first_var.sum() ** 2 / (first_var**2 / (np.array(ns[:2]) - 1)).sum()
                )
                margin = t.ppf(0.975, df) * se
                cmargin = t.ppf(0.975, ns[-1] - 1) * sd / np.sqrt(ns[-1])
                assert abs(means[-2] - means[-1] - paired) < 0.04
                rows.append(
                    [
                        key,
                        label,
                        ns[0],
                        ns[1],
                        ns[-1],
                        means[0],
                        means[1],
                        first,
                        first - margin,
                        first + margin,
                        means[3] - means[2],
                        means[0] - means[2],
                        means[3] - means[1],
                        means[-2],
                        means[-1],
                        paired,
                        paired - cmargin,
                        paired + cmargin,
                    ]
                )
    effects = pd.DataFrame(
        rows,
        columns=[
            "source_table",
            "outcome",
            "keto_first_n",
            "usual_first_n",
            "paired_n",
            "first_keto_change",
            "first_usual_change",
            "first_period_difference",
            "first_low95",
            "first_high95",
            "second_period_difference",
            "keto_first_within_sequence",
            "usual_first_within_sequence",
            "both_keto_change",
            "both_usual_change",
            "reported_paired_difference",
            "paired_low95",
            "paired_high95",
        ],
    )
    table(effects, "randomized.csv", write)
    target = effects.loc[
        (effects.source_table == "Tab2")
        & (effects.outcome == "Daily function (ADCS-ADL)")
    ].iloc[0]
    keto_first, usual_first = target.keto_first_n, target.usual_first_n
    paired_n, effect = target.paired_n, target.reported_paired_difference
    first, second = target.first_period_difference, target.second_period_difference
    tipping = []
    # Figure 1 counts two ketogenic withdrawals in period 1 and three in period 2.
    for desired in (2, 0):
        shift = (effect - desired) * paired_n / 5
        tipping.append(
            [
                desired,
                shift,
                first - 2 * shift / keto_first,
                second - 3 * shift / usual_first,
            ]
        )
    table(
        pd.DataFrame(
            tipping,
            columns=[
                "target_paired_difference",
                "downward_shift_per_missing",
                "revised_first_period_difference",
                "revised_second_period_difference",
            ],
        ),
        "missing_function.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    compute(a.cache, a.write)
