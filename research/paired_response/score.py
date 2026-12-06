"""Compare held-out Brier losses and quantify directly observed joint response."""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "clinical_decision_transfer"))
from clinical import difference


def summarize():
    rows = pd.read_csv(ROOT / "observed.csv")
    arms = {}
    for arm, table in rows.groupby("arm"):
        first, second = table["first"], table["second"]
        both = int(table.loc[first.eq("yes") & second.eq("yes"), "people"].sum())
        possible = int(table.loc[first.ne("no") & second.ne("no"), "people"].sum())
        arms[arm] = {
            "total": int(table.people.sum()),
            "first": int(table.loc[first.eq("yes"), "people"].sum()),
            "second": int(table.loc[second.eq("yes"), "people"].sum()),
            "both": both,
            "unresolved": possible - both,
        }
    active, control = arms["active"], arms["comparator"]
    a, c = active["both"], control["both"]
    n, m = active["total"], control["total"]
    return {
        "arms": arms,
        "difference_newcombe95": difference(a, n, c, m),
        "missing_outcome_bounds": [
            a / n - (c + control["unresolved"]) / m,
            (a + active["unresolved"]) / n - c / m,
        ],
    }


def score():
    direct = summarize()
    scores = []
    evaluated = {arm: [0, 0] for arm in direct["arms"]}
    for test in (0, 1):
        forecasts = pd.read_csv(ROOT / f"forecast{1 - test}.csv").set_index("arm")
        counts = pd.read_csv(ROOT / f"development{test}.csv")
        for arm, cells in counts.groupby("arm"):
            n = int(cells.people.sum())
            y = int(
                cells.loc[
                    cells["first"].eq("yes") & cells["second"].eq("yes"), "people"
                ].sum()
            )
            evaluated[arm][0] += n
            evaluated[arm][1] += y
            for method, p in forecasts.loc[arm].items():
                if not 0 <= p <= 1:
                    raise ValueError("Invalid probability")
                loss = y * (1 - p) ** 2 + (n - y) * p**2
                scores.append(
                    {
                        "test_half": test,
                        "method": method,
                        "people": n,
                        "total_loss": loss,
                    }
                )
    for arm, totals in evaluated.items():
        if totals != [direct["arms"][arm]["total"], direct["arms"][arm]["both"]]:
            raise ValueError("Held-out counts disagree with linked outcomes")
    raw = pd.DataFrame(scores)
    pooled = pd.concat(
        [raw.assign(test_half=raw.test_half.astype(str)), raw.assign(test_half="all")]
    )
    table = pooled.groupby(["test_half", "method"])[["total_loss", "people"]].sum()
    table["brier"] = table.total_loss / table.people
    table[["people", "brier"]].to_csv(ROOT / "scores.csv", float_format="%.9f")
    pivot = table.brier.unstack().loc[["0", "1"]]
    best_baseline = pivot[["pooled_joint", "arm_joint", "independent"]].min(axis=1)
    direct["advance_to_external_validation"] = {
        variant: bool(pivot[variant].lt(best_baseline).all())
        for variant in ["primary", "challenger"]
    }
    (ROOT / "decision.json").write_text(
        json.dumps(direct, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    score()
