"""Score each assigned participant once and compare the treatment contrasts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "paired_response"
ARMS = ("comparator", "active")


def score():
    rows = []
    for test in (0, 1):
        train = 1 - test
        shared = pd.read_csv(PREVIOUS / f"forecast{train}.csv").set_index("arm")
        separate = (
            pd.read_csv(ROOT / f"separate{train}.csv")
            .set_index("arm")
            .add_prefix("separate_")
        )
        if any(
            set(t.index) != set(ARMS) or not t.index.is_unique
            for t in (shared, separate)
        ):
            raise ValueError("Incomplete or duplicate arm forecasts")
        forecasts = (
            shared.rename(
                columns={"primary": "shared_primary", "challenger": "shared_challenger"}
            )
            .join(separate)
            .loc[list(ARMS)]
        )
        if (
            not np.isfinite(forecasts).all().all()
            or ((forecasts < 0) | (forecasts > 1)).any().any()
        ):
            raise ValueError("Invalid probability forecast")
        test_counts = pd.read_csv(PREVIOUS / f"development{test}.csv")
        n = test_counts.groupby("arm").people.sum().reindex(ARMS)
        y = (
            test_counts.loc[
                test_counts["first"].eq("yes") & test_counts["second"].eq("yes")
            ]
            .set_index("arm")
            .people.reindex(ARMS)
        )
        observed = float(y.active / n.active - y.comparator / n.comparator)
        for method, p in forecasts.items():
            contrast = float(p.active - p.comparator)
            loss = y * (1 - p) ** 2 + (n - y) * p**2
            rows.append(
                {
                    "test_half": test,
                    "method": method,
                    "people": int(n.sum()),
                    "comparator_forecast": p.comparator,
                    "active_forecast": p.active,
                    "observed_difference": observed,
                    "forecast_difference": contrast,
                    "absolute_contrast_error": abs(contrast - observed),
                    "brier": loss.sum() / n.sum(),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "heldout.csv", index=False, float_format="%.12f")
    overall = []
    for method, group in out.groupby("method"):
        overall.append(
            {
                "method": method,
                "people": int(group.people.sum()),
                "brier": float(np.average(group.brier, weights=group.people)),
                "mean_absolute_contrast_error": float(
                    group.absolute_contrast_error.mean()
                ),
            }
        )
    pd.DataFrame(overall).to_csv(
        ROOT / "comparison.csv", index=False, float_format="%.12f"
    )
    advance = {}
    for variant in ("primary", "challenger"):
        checks = []
        for metric in ("brier", "absolute_contrast_error"):
            pivot = out.pivot(index="test_half", columns="method", values=metric)
            best = pivot[
                ["pooled_joint", "arm_joint", "independent", f"shared_{variant}"]
            ].min(axis=1)
            checks.append(pivot[f"separate_{variant}"].lt(best).all())
        advance[variant] = all(checks)
    (ROOT / "decision.json").write_text(json.dumps(advance, indent=2) + "\n")


if __name__ == "__main__":
    score()
