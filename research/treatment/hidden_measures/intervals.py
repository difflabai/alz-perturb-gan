"""Quantify uncertainty for a few individually reviewed study designs."""

from __future__ import annotations

import argparse
from math import sqrt
from statistics import NormalDist

from scipy.stats import t

from archive import read_archive
from scan import read, save, setup


def welch(m1, s1, n1, m0, s0, n0):
    if min(n1, n0) < 2:
        raise ValueError("insufficient size")
    x, y = s1**2 / n1, s0**2 / n0
    df = (x + y) ** 2 / (x * x / (n1 - 1) + y * y / (n0 - 1))
    h = t.ppf(0.975, df) * sqrt(x + y)
    x = m1 - m0
    return x, x - h, x + h


def wilson(x, n):
    if not 0 <= x <= n or n == 0:
        raise ValueError("invalid number at risk")
    a = x / n
    z = NormalDist().inv_cdf(0.975)
    h = z * sqrt(a * (1 - a) / n + z * z / (4 * n * n))
    b = a + z * z / (2 * n)
    return a, (b - h) / (1 + z * z / n), (b + h) / (1 + z * z / n)


def newcombe(x, n, y, m):
    a, l, h = wilson(x, n)
    b, ll, hh = wilson(y, m)
    c = a - b
    return (
        100 * c,
        100 * (c - sqrt((a - l) ** 2 + (hh - b) ** 2)),
        100 * (c + sqrt((b - ll) ** 2 + (h - a) ** 2)),
    )


def interval(row):
    if row["estimate"] != "MEAN" or row["dispersion"] != "Standard Deviation":
        raise ValueError("not a simple mean")
    return welch(
        *[
            float(row[x + s])
            for x in ("drug_", "control_")
            for s in ("value", "spread", "n")
        ]
    )


def check(verify):
    d = setup()[0]
    raw = read_archive()
    out = []

    def add(n, i, endpoint, unit, kind, exposed, control, N, M, est):
        out.append(
            {
                "trial": "NCT" + n,
                "idx": i,
                "endpoint": endpoint,
                "unit": unit,
                "method": kind,
                "drug": exposed,
                "control": control,
                "drug_n": N,
                "control_n": M,
                "difference": round(est[0], 6),
                "low95": round(est[1], 6),
                "high95": round(est[2], 6),
            }
        )

    selected = [r for r in read("row_pairs.csv.gz") if r["level"] != "set aside"]

    def pick(n, i, who="", tag=""):
        (r,) = [
            r
            for r in selected
            if r["trial"] == "NCT" + n
            and int(r["idx"]) == i
            and (n != "00587678" or r["name"] == "ezetimibe")
            and (not who or r["drug_id"] == who)
            and tag.lower() in r["label"].lower()
        ]
        return r

    def mean(n, i, label, kind="Welch", who="", tag=""):
        r = pick(n, i, who, tag)
        add(
            n,
            i,
            label,
            r["unit"],
            kind,
            r["drug_value"],
            r["control_value"],
            r["drug_n"],
            r["control_n"],
            interval(r),
        )

    def events(n, i, label, kind="Newcombe", who=""):
        r = pick(n, i, who)
        if r["difference_unit"] != "percentage points":
            raise ValueError("not a risk")
        a, b, N, M = [
            int(r[k]) for k in ["drug_value", "control_value", "drug_n", "control_n"]
        ]
        add(n, i, label, "percentage points", kind, a, b, N, M, newcombe(a, N, b, M))

    if d == "copd":
        for n, i, label in [
            ("00587678", 10, "Ezetimibe · six-minute walk at two years"),
            ("00600028", 2, "Thalidomide · respiratory score, first period"),
            ("00759811", 1, "Methotrexate · change in six-minute walk, week 12"),
            ("00987415", 3, "Allopurinol · change in six-minute walk"),
            ("01699685", 1, "Glycopyrronium · air breathed in, first period"),
            ("03528902", 2, "Tamoxifen · six-minute walk at week 24"),
        ]:
            mean(n, i, label, tag="Week 24" if n == "03528902" else "")
        for a, name in [("OG001", "fixed dose"), ("OG002", "escalating dose")]:
            mean(
                "01586156",
                5,
                "Carvedilol · six-minute walk at six months, " + name,
                who=a,
                tag="6 months",
            )
        events("00953212", 8, "Amiodarone · respiratory failure")
        for name, code in [("saline", "OG001"), ("lactated Ringer’s", "OG003")]:
            events(
                "02641561",
                3,
                "Indomethacin · respiratory distress with " + name,
                who=code,
            )
        n = "00975195"
        a = raw["NCT" + n]["results"]["14"]["analyses"][0]
        assert (
            a["groupDescription"] == "Week 52 visit"
            and "withdrawal minus fluticasone maintenance" in a["estimateComment"]
        )
        r = pick(n, 14, tag="Week 52")
        add(
            n,
            14,
            "Fluticasone · keep versus withdraw, six-minute walk",
            "meters",
            "trial interval, sign reversed",
            r["drug_value"],
            r["control_value"],
            r["drug_n"],
            r["control_n"],
            [-float(a[k]) for k in ["paramValue", "ciUpperLimit", "ciLowerLimit"]],
        )
    if d == "osteo":
        events("00708175", 5, "Pioglitazone · people with confirmed fractures")
    if d == "alz":
        mean("01965756", 1, "Metformin · words at week 8", "Welch, first period")
        mean("01965756", 2, "Metformin · Trails B at week 8", "Welch, first period")
        mean("02986659", 14, "Metformin · change on MoCA", "Welch, first period")
        for i, task in [(6, "MoCA"), (7, "Trails"), (8, "ADAS-Cog"), (9, "ADCS-ADL")]:
            mean(
                "04002674",
                i,
                "Nilotinib · change on " + task,
                "sensitivity using registry SD and counts",
            )
        n = "04002674"
        trial = raw["NCT" + n]
        a, b = trial["falls"][0]["stats"]
        assert (a["groupId"], b["groupId"]) == ("EG000", "EG001")
        assert [g["title"] for g in trial["safety"]] == ["Placebo", "200 mg Nilotinib"]
        assert (a["numEvents"], b["numEvents"]) == (21, 6)
        x, y, N, M = b["numAffected"], a["numAffected"], b["numAtRisk"], a["numAtRisk"]
        add(
            n,
            1,
            "Nilotinib · people in the nonserious falls table",
            "percentage points",
            "Newcombe",
            x,
            y,
            N,
            M,
            newcombe(x, N, y, M),
        )
        for who in ["OG001", "OG002"]:
            events(
                "04066023", 7, "Zolmitriptan · back to activity at 20 minutes", who=who
            )
    save("intervals.csv", out, verify)
    print(d, len(out), "intervals")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    check(not p.parse_args().write)
