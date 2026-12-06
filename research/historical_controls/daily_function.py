"""Link walking, caregiver-rated independence and delayed memory in the independent ADEPT trial."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "absolute_benefit"))
from score import risk_difference

sys.path.insert(0, str(ROOT.parent / "functional_transport"))
from prepare import fetch

WORKBOOK = dict(
    filename="ADEPT_Data.xlsx",
    sha256="0f6fa60e2322737269d4adb04e83a8a0cc7179b6363a472d0b0c41fe98c2afad",
    url="https://dataverse.harvard.edu/api/access/datafile/:persistentId?persistentId=doi:10.7910/DVN/ER8ICT/A6HAVX",
)


def maintained(change, strict=False):
    event = change.gt(0) if strict else change.ge(0)
    return event.astype("boolean").where(change.notna())


def summarize(raw):
    if (
        raw.duplicated(["IDn", "Timepoint"]).any()
        or raw.groupby("IDn").Arm.nunique().ne(1).any()
    ):
        raise ValueError("Unexpected repeated visit or allocation")
    possible = 40 - raw["DAD.NA"]
    if possible.dropna().le(0).any() or raw.DAD_Assess_Total.gt(possible).any():
        raise ValueError("Invalid DAD item count")
    raw = raw.assign(
        function=100 * raw.DAD_Assess_Total / possible,
        walk_metres=0.9144 * raw.Six_Min_Walk,
        recall=raw.Delay_Memr,
    )
    fields = ["function", "walk_metres", "recall"]
    before = raw.loc[raw.Timepoint.eq("Baseline")].set_index("IDn")
    after = raw.loc[raw.Timepoint.eq("Week_26")].set_index("IDn").reindex(before.index)
    if len(before) != raw.IDn.nunique() or before.Arm.value_counts().to_dict() != {
        "AEx": 39,
        "ST": 37,
    }:
        raise ValueError("Randomized arm counts differ from ADEPT")
    change = after[fields] - before[fields]
    function, walk, recall = (
        maintained(change.function),
        maintained(change.walk_metres, strict=True),
        maintained(change.recall),
    )
    rows = []
    for name, event in [
        ("any walking gain", walk),
        ("maintained DAD", function),
        ("maintained delayed recall", recall),
        ("walking gain and maintained DAD", walk & function),
        ("maintained DAD and delayed recall", function & recall),
    ]:
        active, control = (event[before.Arm.eq(arm)] for arm in ["AEx", "ST"])
        a, c = int(active.sum()), int(control.sum())
        n, m = int(active.count()), int(control.count())
        low, delta, high = risk_difference(a, n, c, m)
        rows.append(
            dict(
                outcome=name,
                active_n=len(active),
                control_n=len(control),
                active_known=n,
                control_known=m,
                active_events=a,
                control_events=c,
                known_difference=delta,
                low95=low,
                high95=high,
                all_randomized_min=a / len(active)
                - (c + len(control) - m) / len(control),
                all_randomized_max=(a + len(active) - n) / len(active)
                - c / len(control),
            )
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    data = pd.read_excel(fetch(WORKBOOK), sheet_name="ADEPT_Data.csv")
    summarize(data).to_csv(
        ROOT / "adept_outcomes.csv", index=False, float_format="%.9f"
    )
