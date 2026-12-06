"""Compare all seven clinician global ratings, with ties and differing denominators."""

import json
from math import sqrt

import numpy as np
import pandas as pd
from outcomes import ROOT, difference
from scipy.stats import norm


def main():
    entries = []
    table = pd.read_csv(ROOT / "ordinal.csv").set_index(["cohort", "arm"])
    for cohort in (0, 1):
        counts = pd.read_csv(ROOT / f"cohort{cohort}.csv").set_index("arm")
        a = table.loc[(cohort, "active")].to_numpy()
        c = table.loc[(cohort, "comparator")].to_numpy()
        for row, arm in [(a, "active"), (c, "comparator")]:
            if (
                row.sum() != counts.loc[arm, "analyzed"]
                or row[:3].sum() != counts.loc[arm, "events"]
            ):
                raise ValueError(
                    "Global ratings disagree with clinical analysis counts"
                )
        # Lower rating is better. Compare every category pair, counting ties as half.
        levels = np.arange(7)
        pairs = (levels[:, None] < levels).astype(float) + 0.5 * (
            levels[:, None] == levels
        )
        active_placement = pairs @ (c / c.sum())
        control_placement = (a / a.sum()) @ pairs
        superiority = float((a / a.sum()) @ active_placement)
        variance = sum(
            float(n @ (v - superiority) ** 2) / ((n.sum() - 1) * n.sum())
            for n, v in [(a, active_placement), (c, control_placement)]
        )
        delta = norm.ppf(0.975) * sqrt(variance)
        entries.append(
            {
                "cohort": cohort,
                "unchanged_or_improved_active": int(a[:4].sum()),
                "unchanged_or_improved_placebo": int(c[:4].sum()),
                "unchanged_or_improved_difference_and_95ci": difference(
                    a[:4].sum(), a.sum(), c[:4].sum(), c.sum()
                ),
                "moderate_or_marked_improvement_difference_and_95ci": difference(
                    a[:2].sum(), a.sum(), c[:2].sum(), c.sum()
                ),
                "probability_better_plus_half_ties": superiority,
                "independent_group_placement_95ci": [
                    max(0, superiority - delta),
                    min(1, superiority + delta),
                ],
            }
        )
    (ROOT / "details.json").write_text(
        json.dumps(entries, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
