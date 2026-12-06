"""WHELD nursing-home trial, proxy-rated quality of life at nine months."""

import pyreadstat

URL = "https://zenodo.org/records/4964563/files/WHELDballardetalPLOSMedicine.anonsav.sav?download=1"
SHA256 = "644d17079a50cfa8e66aa5b23ed556b6858f0ca46278a9b613f53436ba88f371"
FILENAME = "wheld.sav"
CONTROL = "usual care"


def load(path):
    cols = [
        "WHELD_ID",
        "Treat",
        "DEMQOL_proxy_0",
        "DEMQOL_proxy_1",
        "FAST_0",
        "FAST_1",
        "Death_new",
    ]
    data, meta = pyreadstat.read_sav(path, usecols=cols)
    if meta.variable_value_labels["Treat"] != {0.0: "TAU", 1.0: "WHELD"}:
        raise ValueError("Unexpected treatment labels")
    frame = data.set_index("WHELD_ID")
    return frame.assign(
        arm=frame.Treat.map({0: CONTROL, 1: "WHELD"}),
        baseline=frame.DEMQOL_proxy_0,
        margin=frame.DEMQOL_proxy_1 - frame.DEMQOL_proxy_0,
    )


def additional_outcomes(data):
    result = {}
    for arm, frame in data.groupby("arm"):
        # Code 1 is recorded death without completing follow-up. Code 2 has a follow-up.
        no_assessment_death = frame.Death_new.eq(1)
        if frame.loc[no_assessment_death, "margin"].notna().any():
            raise ValueError(
                "Death status inconsistent with the expected assessment coding"
            )
        successes = int(frame.margin.ge(0).sum())
        unknown = int((frame.margin.isna() & ~no_assessment_death).sum())
        staged = frame.loc[frame.FAST_0.notna() & frame.FAST_1.notna()]
        result[arm] = {
            "paired_function_stage": len(staged),
            "worse_broad_stage": int((staged.FAST_1 > staged.FAST_0).sum()),
            "paired_proxy_among_staged": int(staged.margin.count()),
            "preserved_proxy_among_staged": int(staged.margin.ge(0).sum()),
            "death_without_followup": int(no_assessment_death.sum()),
            "death_with_followup": int(frame.Death_new.eq(2).sum()),
            "death_status_missing": int(frame.Death_new.isna().sum()),
            "remaining_unknown": unknown,
            "completed_followup_proxy_scores": int(frame.DEMQOL_proxy_1.notna().sum()),
            "composite_response_bounds": [
                successes / len(frame),
                (successes + unknown) / len(frame),
            ],
        }
    return result
