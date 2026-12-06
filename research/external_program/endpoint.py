from math import hypot


def estimate(row):
    factor = 78 / row["weeks"]
    return (
        (row["placebo_change"] - row["active_change"]) * factor,
        hypot(row["placebo_se"], row["active_se"]) * factor,
    )


def clinical_scale(effect, row):
    return effect * row["weeks"] / 78
