"""Open the combination outcomes, test the frozen forecasts and estimate factorial contrasts."""

import json
import sys

import numpy as np
import pandas as pd
from forecast import COLS, counts, design
from regimen import ARMS, ROOT
from scipy.stats import binomtest, norm

sys.path.append(str(ROOT.parent))
from dose_retention.evaluate import box_bounds, exact_box, mover

CONTRASTS = {
    "first minus neither": [-1, 1, 0, 0],
    "second minus neither": [-1, 0, 1, 0],
    "both minus neither": [-1, 0, 0, 1],
    "both minus first": [0, -1, 0, 1],
    "both minus second": [0, 0, -1, 1],
    "first marginal effect": [-0.5, 0.5, -0.5, 0.5],
    "second marginal effect": [-0.5, -0.5, 0.5, 0.5],
    "additive interaction": [1, -1, -1, 1],
}


def summarize(table, spec, event):
    n = table.sum(axis=1)
    endpoints = {"primary": event}
    endpoints.update(
        {
            label: np.arange(4) == i
            for i, label in enumerate(spec["states"])
            if i not in spec["unused"]
        }
    )
    effects, arms = [], []
    for endpoint, mask in endpoints.items():
        x = table[:, mask].sum(axis=1)
        rate = x / n
        wilson = np.array(
            [binomtest(a, b).proportion_ci(method="wilson") for a, b in zip(x, n)]
        )
        joint = exact_box(x, n)
        missing = None
        if endpoint == "primary" and spec["unknown"] is not None:
            missing = np.column_stack((rate, (x + table[:, spec["unknown"]]) / n))
        for arm, y, size, p, (lo, hi) in zip((*ARMS, "both"), x, n, rate, wilson):
            arms.append(
                {
                    "endpoint": endpoint,
                    "arm": arm,
                    "events": y,
                    "participants": size,
                    "rate": p,
                    "lower95": lo,
                    "upper95": hi,
                }
            )
        for name, coeff in CONTRASTS.items():
            w = np.asarray(coeff)
            lo, hi = mover(w, rate, wilson)
            blo, bhi = box_bounds(w, joint)
            ml, mu = (None, None) if missing is None else box_bounds(w, missing)
            effects.append(
                {
                    "endpoint": endpoint,
                    "contrast": name,
                    "estimate": w @ rate,
                    "lower95": lo,
                    "upper95": hi,
                    "simultaneous_lower95": blo,
                    "simultaneous_upper95": bhi,
                    "missing_min": ml,
                    "missing_max": mu,
                }
            )
    pd.DataFrame(arms).to_csv(ROOT / "risks.csv", index=False, float_format="%.12g")
    pd.DataFrame(effects).to_csv(
        ROOT / "contrasts.csv", index=False, float_format="%.12g"
    )


def main():
    spec, allowed, event = design()
    table = np.stack([counts(arm) for arm in (*ARMS, "both")])
    if table[:, ~allowed].any():
        raise ValueError("Impossible observed outcome")
    summarize(table, spec, event)
    test = table[-1]
    n = test.sum()
    frequencies = test / n
    primary = frequencies[event].sum()
    candidates = pd.read_csv(ROOT / "frozen.csv")
    score_rows, differences, losses = [], [], {}
    for _, row in candidates.iterrows():
        p = row[COLS].to_numpy(dtype=float)
        if (
            not np.isclose(p.sum(), 1)
            or np.any(p < 0)
            or p[~allowed].any()
            or not np.isclose(row.primary_risk, p[event].sum())
        ):
            raise ValueError("Invalid frozen forecast")
        loss = -np.log(np.maximum(p[allowed], 1e-12))
        losses[row.source, row.rule] = loss
        score_rows.append(
            {
                "source": row.source,
                "rule": row.rule,
                "observed": primary,
                "forecast": row.primary_risk,
                "absolute_error_pp": 100 * abs(row.primary_risk - primary),
                "log_loss": frequencies[allowed] @ loss,
                "floored_valid_categories": int((p[allowed] < 1e-12).sum()),
            }
        )
    scores = pd.DataFrame(score_rows)
    scores.to_csv(ROOT / "scores.csv", index=False, float_format="%.12g")
    refs = scores.loc[scores.source == "empirical"]
    decisions = []
    for model in scores.loc[scores.source != "empirical"].itertuples():
        for ref in refs.itertuples():
            delta = losses[model.source, model.rule] - losses[ref.source, ref.rule]
            mean = frequencies[allowed] @ delta
            se = np.sqrt(frequencies[allowed] @ (delta - mean) ** 2 / (n - 1))
            radius = norm.ppf(0.975) * se
            differences.append(
                {
                    "source": model.source,
                    "rule": model.rule,
                    "reference": ref.rule,
                    "difference": mean,
                    "lower95": mean - radius,
                    "upper95": mean + radius,
                }
            )
        decisions.append(
            {
                "source": model.source,
                "rule": model.rule,
                "beats_all": bool(
                    model.log_loss < refs.log_loss.min()
                    and model.absolute_error_pp < refs.absolute_error_pp.min()
                ),
            }
        )
    pd.DataFrame(differences).to_csv(
        ROOT / "loss_differences.csv", index=False, float_format="%.12g"
    )
    (ROOT / "decision.json").write_text(json.dumps(decisions, indent=2) + "\n")


if __name__ == "__main__":
    main()
