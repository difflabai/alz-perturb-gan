"""Convert reported endpoints to a signed benefit and its approximate SE."""

from math import hypot, log, sqrt
from statistics import NormalDist

Z = NormalDist().inv_cdf(0.975)


def effect(row):
    kind = row["kind"]
    if kind == "risk":
        a, n, b, m = (
            row[key] for key in ("active", "active_n", "control", "control_n")
        )
        if not (0 < a <= n and 0 < b <= m):
            raise ValueError("a nonzero participant risk in both arms is required")
        value = -log((a / n) / (b / m))
        se = sqrt(1 / a - 1 / n + 1 / b - 1 / m)
    elif kind == "change" and "active_se" in row:
        value = row["active_change"] - row["control_change"]
        se = hypot(row["active_se"], row["control_se"])
    else:
        value, low, high = (row[key] for key in ("estimate", "lower", "upper"))
        if not low < value < high:
            raise ValueError("interval does not bracket the point estimate")
        if kind == "rate":
            value, low, high = -log(value), -log(high), -log(low)
        elif kind != "change":
            raise ValueError(f"unsupported endpoint: {kind}")
        return value, (high - low) / (2 * Z), low, high
    return value, se, value - Z * se, value + Z * se
