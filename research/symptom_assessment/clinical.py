"""Cross-tabulate pain and agitation recorded at the same nine-month assessment."""

import pandas as pd
from prepare import ROOT, participants


def main():
    d = participants()
    arms = []
    cells = []
    for arm, g in d.groupby("arm"):
        paired = g.dropna(subset=["outcome", "followup_companion"])
        ap = g.dropna(subset=["baseline", "outcome"])
        arms.append(
            {
                "arm": arm,
                "assigned": len(g),
                "paired_pain": len(ap),
                "mean_pain_change": (ap.outcome - ap.baseline).mean(),
                "measured_pain": g.outcome.count(),
                "any_pain": g.outcome.ge(3).sum(),
                "moderate_or_severe": g.outcome.ge(8).sum(),
                "pain_and_agitation_measured": len(paired),
                "death_no_followup": g.death.eq(1).sum(),
                "missing_pain_other": (g.outcome.isna() & ~g.death.eq(1)).sum(),
            }
        )
        for threshold in [3, 8]:
            for agitated, h in paired.groupby(paired.followup_companion.gt(0)):
                cells.append(
                    {
                        "arm": arm,
                        "abbey_threshold": threshold,
                        "agitation_present": agitated,
                        "people": len(h),
                        "pain_at_or_above_threshold": h.outcome.ge(threshold).sum(),
                    }
                )
    pd.DataFrame(arms).to_csv(ROOT / "arms.csv", index=False, float_format="%.8f")
    pd.DataFrame(cells).to_csv(ROOT / "linked.csv", index=False)


if __name__ == "__main__":
    main()
