"""Join frozen predictions to external observed counts, retaining missing outcomes."""

import json
from math import hypot
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent

METHODS = [
    "no_difference",
    "ontarget",
    "transcend",
    "shrunk_transcend",
    "ridge",
    "primary",
    "challenger",
]


def contrast(term, trial, a, na, c, nc):
    active, control = a / na, c / nc
    la, ua = binomtest(int(a), int(na)).proportion_ci(method="wilson")
    lc, uc = binomtest(int(c), int(nc)).proportion_ci(method="wilson")
    delta = active - control
    return dict(
        term=term,
        comparison=trial,
        active=a,
        active_n=na,
        control=c,
        control_n=nc,
        difference_per_1000=1000 * delta,
        lower_95=1000 * (delta - hypot(active - la, uc - control)),
        upper_95=1000 * (delta + hypot(ua - active, control - lc)),
    )


def arm_counts(row, prefixes):
    return tuple(
        sum(row[p + "_" + k] for p in prefixes)
        for k in ("active", "active_n", "control", "control_n")
    )


def main():
    source = pd.read_csv(ROOT / "source.csv").set_index("term")
    external = pd.read_csv(ROOT / "external.csv").set_index("term")
    frozen = pd.read_csv(ROOT / "forecasts.csv").set_index("term")
    combined = frozen.join(
        external, how="left", rsuffix="_external", validate="one_to_one"
    )
    observed = combined[combined.system_external.notna()].copy()
    if not (observed.system == observed.system_external).all():
        raise ValueError("matched term changed organ system")
    for k in ("active", "active_n", "control", "control_n"):
        observed[k] = observed["asp_" + k] + observed["clop_" + k]
    pa = (observed.active + 0.5) / (observed.active_n + 1)
    pc = (observed.control + 0.5) / (observed.control_n + 1)
    obs_lor = logit(pa) - logit(pc)
    performance, estimates = [], []
    for method in METHODS:
        predicted = expit(logit(pc) + observed[method])
        risk_err = 1000 * (predicted - observed.active / observed.active_n)
        performance.append(
            dict(
                method=method,
                frozen=len(frozen),
                matched=len(observed),
                treated_risk_mae_per_1000=risk_err.abs().mean(),
                log_odds_ratio_mae=(observed[method] - obs_lor).abs().mean(),
            )
        )
        for term in observed.index:
            estimates.append(
                dict(
                    term=term,
                    method=method,
                    forecast_log_odds_ratio=observed.at[term, method],
                    observed_log_odds_ratio=obs_lor[term],
                    forecast_active_per_1000=1000 * predicted[term],
                    observed_active_per_1000=1000
                    * observed.at[term, "active"]
                    / observed.at[term, "active_n"],
                )
            )
    spec = json.loads((ROOT / "design.json").read_text())
    clinical = []
    for term in dict.fromkeys(spec["focus"] + spec["harm_terms"]):
        for name, frame, prefixes in [
            ("ONTARGET vs ramipril", source, ["ont"]),
            ("TRANSCEND vs placebo", source, ["tra"]),
            ("PRoFESS pooled vs placebo", external, ["asp", "clop"]),
            ("PRoFESS aspirin/dipyridamole", external, ["asp"]),
            ("PRoFESS clopidogrel", external, ["clop"]),
        ]:
            if term in frame.index:
                clinical.append(
                    contrast(term, name, *arm_counts(frame.loc[term], prefixes))
                )
    for name, rows in [
        ("comparison", performance),
        ("scored", estimates),
        ("clinical", clinical),
    ]:
        pd.DataFrame(rows).to_csv(
            ROOT / (name + ".csv"), index=False, float_format="%.10g"
        )
    pd.DataFrame(
        {"term": frozen.index, "reported_in_profess": frozen.index.isin(external.index)}
    ).to_csv(ROOT / "availability.csv", index=False)


if __name__ == "__main__":
    main()
