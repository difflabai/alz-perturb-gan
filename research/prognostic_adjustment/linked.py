"""Summarize exploratory clinical responder contrasts and randomized missing-outcome bounds."""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from absolute_benefit.score import risk_difference


def main():
    plan = json.loads((ROOT / "design.json").read_text())
    rules = json.loads((ROOT / "responder_definitions.json").read_text())
    g = pd.read_csv(ROOT / "clinical.csv").set_index("arm", verify_integrity=True)
    a, c = plan["active"], plan["control"]
    na, nc = (plan["randomized"][arm] for arm in [a, c])
    ma, mc = (int(g.at[arm, "paired"]) for arm in [a, c])
    rows = []
    for name, definition in rules.items():
        count = g[definition["count"]].copy()
        if "subtract" in definition:
            count -= g[definition["subtract"]]
        ea, ec = int(count[a]), int(count[c])
        low, diff, high = 100 * risk_difference(ea, ma, ec, mc)
        rows.append(
            dict(
                outcome=name,
                active_events=ea,
                active_measured=ma,
                comparator_events=ec,
                comparator_measured=mc,
                difference_pp=diff,
                lower95=low,
                upper95=high,
                min_if_missing_unknown=100 * (ea / na - (ec + nc - mc) / nc),
                max_if_missing_unknown=100 * ((ea + na - ma) / na - ec / nc),
            )
        )
    pd.DataFrame(rows).to_csv(
        ROOT / "responder_contrasts.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    main()
