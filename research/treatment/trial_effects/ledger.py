"""Human-readable comparisons derived from the signed, machine-readable review."""

import argparse
from decimal import Decimal

import pandas as pd

from adjudicate import PROJECTS, therapy

NAMES = {"copd": "COPD", "osteo": "Osteoporosis", "alz": "Alzheimer’s disease"}
TITLES = {
    "fev1": "Lung function",
    "rate": "Exacerbations",
    "fracture": "New vertebral fractures",
    "density": "Bone density",
    "cognition": "Cognitive measures",
    "global": "Combined measures",
}
RESULT = {"pass": "Favorable", "fail": "Miss", "unknown": "Unknown"}


def fmt(x):
    return f"{Decimal(x):f}".replace("-", "−") if x else "—"


def contrast(r):
    if r.estimate == "":
        return "—"
    units = {
        "fev1": "L",
        "rate": "events/year",
        "density": "percentage points",
        "global": "points",
        "cognition": "points",
    }
    if r.scale == "ratio":
        unit = (
            "odds ratio"
            if r.trial == "NCT01575834"
            else ("rate ratio" if r.family == "rate" else "risk ratio")
        )
    else:
        unit = {
            "TIOTROPIUM": "L·h",
            "REVEFENACIN": "mL",
            "NEFLAMAPIMOD": "z",
            "RILAPLADIB": "composite units",
        }.get(r.name, units[r.family])
    first = r.first == "active"

    def oriented(x):
        return fmt(x if first else str(-Decimal(x)))

    effect = oriented(r.estimate) + " " + unit
    if r.lower95:
        a, b = (r.lower95, r.upper95) if first else (r.upper95, r.lower95)
        effect += f" [{oriented(a)}, {oriented(b)}]"
    if r.interval_type == "credible":
        effect += " credible"
    if r.p:
        effect += " P " + r.p.replace("<", "&lt;").replace(">", "&gt;")
    if r.source == "registry_test_displayed_delta":
        effect += " †"
    return effect


def run(s, write):
    r = therapy(s)
    z = pd.read_csv(r / "adjudicated.csv", dtype=str, keep_default_na=False)
    out = [
        f"# {NAMES[s]} · active treatment versus placebo",
        "Each row uses the [prespecified endpoint](PROTOCOL.md) in the [study population](populations.csv). The drug name links to the trial. A paper link marks a comparison supplied by the matching publication. A favorable result means the fixed test passed. A miss includes an inconclusive comparison. Unknown means we could not verify an eligible test.",
        "Effects are active minus placebo, or active divided by placebo for ratios, with reported two-sided 95% intervals where available. A dagger marks a difference calculated from displayed arm values accompanying a reported comparison test. Serious event columns count people with one or more serious events over each posted safety period. The windows and populations may differ from those used for efficacy. Raw counts do not establish causation or comparable tolerability.",
    ]
    for family, group in z.groupby("family", sort=False):
        out.append("## " + TITLES[family])
        body = [
            "| Drug | Fixed measure and visit | Effect | Result | Serious events on active | On placebo |",
            "|---|---|---|---|---:|---:|",
        ]
        for a in group.itertuples():
            label = a.name.title() if a.name.isalpha() else a.name
            src = f"[{label}]({a.record})" + (
                f" · [paper]({a.citation})" if a.citation else ""
            )
            body.append(
                f"| {src} | {a.measure}, {a.visit} | {contrast(a)} | {RESULT[a.outcome]} | {a.active_serious}/{a.active_safety_n} | {a.placebo_serious}/{a.placebo_safety_n} |"
            )
        out.append("\n".join(body))
    out.append("## Interpretation and exceptions")
    for a in z.itertuples():
        label = a.name.title() if a.name.isalpha() else a.name
        out.append(f"**{label}.** {a.note}")
    out.append(
        "[Arm values, denominators, analysis indices and source conventions](adjudicated.csv) · [Additional measurements](secondary.csv) · [Trial interpretation](README.md)"
    )
    path = r / "TRIALS.md"
    result = "\n\n".join(out) + "\n"
    if write:
        path.write_text(result)
    if result != path.read_text():
        raise ValueError("Ledger mismatch")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    for s in PROJECTS:
        run(s, args.write)
