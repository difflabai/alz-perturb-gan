"""Count prespecified alternate outcomes and describe missing early measurements."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    design = json.loads((ROOT / "design.json").read_text())
    train = pd.read_csv(ROOT / "development.csv")
    d = pd.read_csv(ROOT / "target_inputs.csv").merge(
        pd.read_csv(ROOT / "target_outcomes.csv"), on="key", validate="one_to_one"
    )
    x = train[["earlier", "later"]].dropna().earlier
    known = d.earlier.dropna()
    status = {
        "source_rows": len(train),
        "source_pairs": len(x),
        "source_earlier_range": [x.min(), x.max()],
        "source_earlier_median": x.median(),
        "target_rows": len(d),
        "target_pairs": len(d[["earlier", "later"]].dropna()),
        "target_earlier_range": [known.min(), known.max()],
        "target_earlier_median": known.median(),
        "target_earlier_outside_training_range": int(
            (~known.between(x.min(), x.max())).sum()
        ),
    }
    (ROOT / "coverage.json").write_text(
        json.dumps(status, indent=2, allow_nan=False) + "\n"
    )
    if design["unit"] == "ADCS-ADL points":
        change = d.later - d.earlier
        endpoints = {"loss_at_least_4_points": change.le(-4).where(change.notna())}
    elif design["unit"] == "Timed Up and Go seconds":
        endpoints = {"FAC_below_4": d.ambulation.lt(4).where(d.ambulation.notna())}
    else:
        endpoints = {"end_below_350m": d.later.lt(350).where(d.later.notna())}
    rows = []
    for name, outcome in endpoints.items():
        frame = d.assign(event=outcome)
        for (arm, measured), group in frame.groupby(["arm", frame.earlier.notna()]):
            rows.append(
                {
                    "endpoint": name,
                    "arm": arm,
                    "earlier_measured": measured,
                    "participants": len(group),
                    "observed": int(group.event.count()),
                    "events": int(group.event.sum()),
                }
            )
    pd.DataFrame(rows).to_csv(ROOT / "secondary.csv", index=False)


if __name__ == "__main__":
    main()
