"""Score the frozen count distributions and quantify the randomized clinical contrasts."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from absolute_benefit.score import risk_difference


def clinical_row(name, a, c, direction, randomized):
    x, n = a
    y, m = c
    na, nc = randomized
    if na < n or nc < m:
        raise ValueError("More observed participants than randomized")
    lo, effect, hi = np.sort(direction * 100 * risk_difference(x, n, y, m))
    missing = np.sort(
        direction
        * 100
        * np.array([x / na - (y + nc - m) / nc, (x + na - n) / na - y / nc])
    )
    return dict(
        outcome=name,
        treated_events=x,
        treated_assessed=n,
        control_events=y,
        control_assessed=m,
        treated_randomized=na,
        control_randomized=nc,
        benefit_pp=effect,
        lower95=lo,
        upper95=hi,
        missing_min_pp=missing[0],
        missing_max_pp=missing[1],
    )


def score(path, n, events, panel):
    table = pd.read_csv(path).set_index("treated_events", verify_integrity=True)
    if (
        list(table.index) != list(range(n + 1))
        or not np.isfinite(table).all().all()
        or table.lt(0).any().any()
    ):
        raise ValueError("Invalid frozen distribution")
    np.testing.assert_allclose(table.sum(), 1, rtol=0, atol=1e-9)
    actual = events / n
    rows = []
    for method, dist in table.items():
        p = table.index.to_numpy() @ dist.to_numpy() / n
        bounds = np.searchsorted(np.cumsum(dist), [0.025, 0.975])
        rows.append(
            dict(
                panel=panel,
                method=method,
                expected_events=n * p,
                mean_risk=p,
                observed_events=events,
                absolute_risk_error_pp=100 * abs(actual - p),
                negative_log_score=-np.log(dist.at[events]),
                brier=actual * (1 - p) ** 2 + (1 - actual) * p**2,
                lower_count=bounds[0],
                upper_count=bounds[1],
                covers=bool(bounds[0] <= events <= bounds[1]),
            )
        )
    return rows


def main():
    plan = json.loads((ROOT / "design.json").read_text())
    obs = json.loads((ROOT / "observed.json").read_text())
    support = json.loads((ROOT / "support.json").read_text())
    n, events = plan["target_treated_n"], obs["treated_events"]
    rows = score(ROOT / "count_probabilities.csv", n, events, "local control")
    rows.extend(score(ROOT / "source_only_counts.csv", n, events, "source only"))
    scores = pd.DataFrame(rows)
    scores.to_csv(ROOT / "scores.csv", index=False, float_format="%.12g")
    local = scores.loc[scores.panel.eq("local control")].set_index("method")
    simple = local.drop(index=["primary", "challenger"])
    best = {m: simple[m].idxmin() for m in ("negative_log_score", "brier")}
    advance = {
        m: bool(
            support["source_in_range"]
            and all(local.at[m, col] < simple[col].min() for col in best)
        )
        for m in ("primary", "challenger")
    }
    (ROOT / "decision.json").write_text(
        json.dumps({"best_simple": best, "advances": advance}, indent=2) + "\n"
    )
    d = plan["direction"]
    earlier = clinical_row(
        "Earlier trial: " + plan["endpoint"],
        plan["source_treated"],
        plan["source_control"],
        d,
        obs["source_randomized"],
    )
    later = clinical_row(
        "Later trial: " + plan["endpoint"],
        [events, n],
        plan["target_control"],
        d,
        obs["target_randomized"],
    )
    clinical = [earlier, later]
    for row in obs["secondary"]:
        clinical.append(
            clinical_row(
                row["outcome"],
                row["treated"],
                row["control"],
                row["direction"],
                row["randomized"],
            )
        )
    pd.DataFrame(clinical).to_csv(
        ROOT / "clinical.csv", index=False, float_format="%.9f"
    )
    decisions = []
    for delta in (2, 5, 10):
        result = (
            "interval above threshold"
            if later["lower95"] > delta
            else (
                "interval below threshold"
                if later["upper95"] < delta
                else "interval crosses threshold"
            )
        )
        decisions.append(
            dict(
                threshold_pp=delta,
                observed_benefit_pp=later["benefit_pp"],
                evidence=result,
            )
        )
    pd.DataFrame(decisions).to_csv(
        ROOT / "thresholds.csv", index=False, float_format="%.9f"
    )


if __name__ == "__main__":
    main()
