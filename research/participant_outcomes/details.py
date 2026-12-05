"""Assess the effect of missing ADCS-ADL endpoints within the permitted scale."""

from cohort import ACTIVITIES


def trial_audit(data):
    if not data[["baseline_adl", "outcome", "later_adl"]].stack().between(0, 78).all():
        raise ValueError("ADCS-ADL outside its defined range")
    active = data.loc[data.arm == 1, "outcome"]
    control = data.loc[data.arm == 0, "outcome"]
    low = active.fillna(0).mean() - control.fillna(78).mean()
    high = active.fillna(78).mean() - control.fillna(0).mean()
    items = {}
    for group, arm in data.groupby("arm"):
        change = arm[list(ACTIVITIES.values())].dropna()
        items[int(group)] = dict(
            complete=len(change),
            any_decline=int(change.lt(0).any(axis=1).sum()),
            decline_by_item={col: int(change[col].lt(0).sum()) for col in change},
        )
    return dict(
        legal_range=[0, 78],
        missing_endpoint_unadjusted_bounds=[low, high],
        exploratory_basic_activity_declines=items,
    )
