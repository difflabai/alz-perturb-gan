"""Build a one-row-per-trial reading guide offline from the frozen data."""

import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "multi"
NAMES = {"copd": "COPD", "osteo": "Osteoporosis", "alz": "Alzheimer’s"}
OUTCOMES = {"pass": "Yes", "fail": "No", "unknown": "Open"}
FAMILY = {
    "fev1": "Airflow",
    "rate": "Flare rate",
    "density": "Density",
    "fracture": "Fractures",
    "cognition": "Thinking",
    "global": "Overall score",
}


def read(k):
    with (DATA / (k + ".csv")).open() as f:
        return list(csv.DictReader(f))


def amounts(t):
    if t["amount_map"] != "matched":
        return "Order unclear"
    raw = t["amounts"]
    if "," not in raw:
        return raw
    extra = {
        "NCT03289143": "dose 1",
        "NCT01739348": "12 mg",
        "NCT01767311": "2.5 mg/kg every two weeks",
        "NCT04701983": "300 mg every two weeks",
        "NCT00423085": "5 cm² patch",
        "NCT01324518": "low",
        "NCT05595642": "every two weeks",
        "NCT05037929": "every two weeks",
    }
    if t["trial"] in extra:
        return extra[t["trial"]]
    m = re.fullmatch(r"([\d.]+)(?:,[\d.]+)+( (?:mg|µg).*)", raw)
    if not m or t["amount_index"] != "1":
        raise ValueError(raw)
    return "".join(m.groups())


def contrast(t):
    if t["amount_map"] != "matched":
        return "No first group identified"
    parts = []
    if t["estimate"]:
        u = t["unit"].lower()
        if t["scale"] == "ratio":
            unit = {
                "fracture": "hazard ratio",
                "rate": "rate ratio",
                "global": "posterior ratio",
            }[t["family"]]
        elif t["family"] == "fev1":
            unit = {
                "percent of baseline": "points of baseline %",
                "ml": "mL",
                "liters*hr": "standardized area",
            }.get(u, "L")
        elif t["family"] == "density":
            unit = "percentage points"
        elif t["family"] == "rate":
            unit = "per year"
        elif t["family"] == "walk":
            unit = "m"
        else:
            unit = "z" if "z-score" in u else "points"
        parts.append(
            t["estimate"]
            + " "
            + unit
            + (" (placebo first)" if t["first_in_estimate"] == "placebo" else "")
        )
    if t["lower95"] and t["upper95"]:
        parts.append(
            "["
            + t["lower95"]
            + ", "
            + t["upper95"]
            + "]"
            + (" credible" if t["interval"] == "credible" else "")
        )
    p = t["p"].lstrip("=")
    if p:
        parts.append("P " + p.replace("<=", "≤").replace("<", "&lt;"))
    if t["other_statistic"]:
        parts.append(t["other_statistic"].replace("<", "&lt;"))
    if t["citation"]:
        parts.append("[Report](" + t["citation"] + ")")
    return " · ".join(parts) or "No matched test"


def name(x):
    n = x["name"]
    return n if re.search("[0-9]", n) else n.capitalize()


def ref(x):
    return "[" + x["trial"] + "](" + x["record"] + ")"


def safety(t):
    if not t["event_groups"]:
        return "Unclear"
    return " vs ".join(
        (t[k + "_serious"] or "?") + "/" + (t[k + "_at_risk"] or "?")
        for k in ["active", "placebo"]
    )


def render():
    d = json.loads((ROOT.parent / "repurpose/freeze.json").read_text())["study"]
    table = read("trials")
    byid = {x["trial"]: x for x in read("combined")}
    patient = {x["trial"]: x for x in read("eligibility")}
    outputs = [
        "# " + NAMES[d] + " · one result per trial",
        "[What the search found](TRIALS.md) · [All doses](multi/all_arms.csv) · [Which studies counted](multi/screen.csv)",
        "## Did the result favor treatment?",
        "We kept the first eligible treatment group, even when another looked better. **Yes** means that group beat placebo on our chosen measure. **No** means it missed that statistical test. **Open** means we could not tell. These answers apply to one comparison. They cannot establish overall benefit, safety or an appropriate dose.",
        "We show the reported comparison or the difference in group values, with 95% intervals where available. Drug comes first unless marked. For ratios, 1 means no change. A larger number helps on measures marked ↑ and a smaller one on ↓. Arrows refer to the outcome or rate, not the sign of a reversed comparison. [Exceptions and sources](multi/trials.csv) include early stops, missing groups, adjusted analyses and tests on different scales.",
        "Serious events show people affected / people at risk, treatment then placebo. A question mark means the denominator is missing. Open the linked record for the collection period and treatment groups. Event counts can span a different period and population from the main result. Do not compare rates across trials.",
    ]
    if d == "copd":
        outputs.append(
            "FEV1 is the volume blown out in the first second. GEM1 and GEM2 identify study arms. Both used a standardized area under the airflow curve. We keep the trial unit field in the download. A percentage-point difference for formoterol uses the displayed values, while its test used geometric means."
        )
    for kind, heading in [
        ("rank", "One additional study per drug for the ranking"),
        ("repeat", "Other eligible studies"),
        ("support", "Outside the ranking"),
    ]:
        rows = [x for x in table if x["status"] == kind]
        if not rows:
            continue
        outputs.extend(
            [
                "## " + heading,
                "| Drug and trial | First group | Measure and visit | Beat placebo? | Comparison | Serious events |\n|---|---|---|---|---|---|",
            ]
        )
        for t in sorted(rows, key=lambda v: (name(v), v["trial"])):
            group = (
                name(t)
                + " "
                + ref(t)
                + (" · stopped" if t["registration"] == "TERMINATED" else "")
            )
            what = (
                "Ratio of iADRS decline"
                if t["trial"] == "NCT03518073"
                else t["measure"]
            )
            endpoint = (
                what + (" ↑" if t["favors"] == "higher" else " ↓") + " · " + t["time"]
            )
            fields = [
                group,
                amounts(t),
                endpoint,
                OUTCOMES[t["outcome"]],
                contrast(t),
                safety(t),
            ]
            outputs[-1] += "\n| " + " | ".join(fields) + " |"
    outputs.extend(
        [
            "## Did the result repeat?",
            "The two largest trials for each drug and type of outcome can differ in dose, test, participants and timing. Counts span [all eligible trials](multi/combined.csv), including the earlier panel. Different rows can refer to the same drug.",
            "| Drug | Outcome | Largest trial | Second largest | Yes / no / open |\n|---|---|---|---|---|",
        ]
    )
    for t in sorted(read("repeats"), key=lambda v: (name(v), v["family"])):
        row = [name(t), FAMILY[t["family"]]]
        for key in ("largest", "next"):
            m = byid[t[key]]
            if (
                any(t[k] != m[k] for k in ("parent", "family"))
                or m["outcome"] != t[key + "_outcome"]
            ):
                raise ValueError(m)
            row.append(
                ref(m)
                + " "
                + OUTCOMES[m["outcome"]]
                + " · "
                + m["amounts"]
                + " · "
                + m["time"]
            )
        row.append(" / ".join(t[k] for k in ["all_passes", "all_fails", "unresolved"]))
        outputs[-1] += "\n| " + " | ".join(row) + " |"
    outputs.extend(
        [
            "## Who could take part?",
            "Selection from the entry criteria for the additional trials. These describe eligibility. Actual enrollment, treatment exposure, stopping and follow-up can differ.",
            "| Drug | Entry criteria |" + "\n|---|---|",
        ]
    )
    for t in sorted(table, key=lambda v: (name(v), v["trial"])):
        r = patient[t["trial"]]
        vals = [
            "Smoking " + r["smoking"].lower() if r["smoking"] else "",
            r["eligibility"],
            r["flare_requirement"],
        ]
        outputs[-1] += (
            "\n| "
            + name(t)
            + " ["
            + t["trial"]
            + "]("
            + r["protocol"]
            + ") | "
            + " · ".join(x.replace("|", " or ") for x in vals if x)
            + " |"
        )
    return "\n\n".join(outputs) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    s = render()
    f = ROOT / "READINGS.md"
    if p.parse_args().check:
        if s != f.read_text():
            raise ValueError("Changed trial guide")
    else:
        f.write_text(s)
