"""Replay a source-only prognosis and estimate the target trial's responder contrast."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
TRANSPORT = ROOT.parent / "functional_transport"
sys.path.insert(0, str(ROOT.parent / "absolute_benefit"))
from score import risk_difference

sys.path.insert(0, str(TRANSPORT))
from rehab_inputs import project

DESIGN = json.loads((TRANSPORT / "design.json").read_text())


def precision(active, control):
    components = np.array([arm.var(ddof=1) / len(arm) for arm in (active, control)])
    variance = components.sum()
    if variance == 0:
        return 0.0, 0.0
    df = variance**2 / (components**2 / [len(active) - 1, len(control) - 1]).sum()
    return np.sqrt(variance), t.ppf(0.975, df) * np.sqrt(variance)


def analyze(data, scores, randomized):
    arms = [DESIGN["active"], DESIGN["control"]]
    if data.index.has_duplicates or not scores.index.equals(data.index):
        raise ValueError("Participant identifiers or score order differ")
    observed = data.loc[data.response.notna() & data.arm.isin(arms)]
    paired = [observed.loc[observed.arm.eq(arm)] for arm in arms]
    n, m = (len(group) for group in paired)
    if min(n, m) < 2:
        raise ValueError(
            "Both arms require at least two observed outcomes for a Welch interval"
        )
    a, c = (int(group.response.sum()) for group in paired)
    na, nc = (int(randomized[arm]) for arm in arms)
    if not (0 <= a <= n <= na and 0 <= c <= m <= nc):
        raise ValueError("Inconsistent trial counts")
    low, effect, high = risk_difference(a, n, c, m)
    results = dict(
        active=arms[0],
        control=arms[1],
        active_randomized=na,
        control_randomized=nc,
        active_observed=n,
        control_observed=m,
        active_responded=a,
        control_responded=c,
        observed_risk_difference=effect,
        newcombe_low95=low,
        newcombe_high95=high,
        randomized_min=a / na - (c + nc - m) / nc,
        randomized_max=(a + na - n) / na - c / nc,
    )
    comparisons = []
    raw_error, raw_half = precision(*(part.response for part in paired))
    for name, predictions in scores.items():
        p = predictions.loc[observed.index]
        if not p.between(0, 1).all():
            raise ValueError(f"Missing or invalid probability for {name}")
        residual = observed.response - p
        active, control = (residual.loc[group.index] for group in paired)
        delta = active.mean() - control.mean()
        se, half = precision(active, control)
        comparisons.append(
            dict(
                method=name,
                brier=(residual**2).mean(),
                rd=delta,
                welch_low95=delta - half,
                welch_high95=delta + half,
                se=se,
                se_ratio=se / raw_error if raw_error else np.nan,
                interval_width_ratio=half / raw_half if raw_half else np.nan,
            )
        )
    return pd.DataFrame([results]), pd.DataFrame(comparisons)


if __name__ == "__main__":
    data, scores, support = project()
    randomized = pd.read_csv(TRANSPORT / "arms.csv").set_index("arm").randomized
    results, adjustments = analyze(data, scores, randomized)
    for name, frame in [
        ("support", support),
        ("randomized_response", results),
        ("adjustment", adjustments),
    ]:
        frame.to_csv(ROOT / f"{name}.csv", index=False, float_format="%.9f")
