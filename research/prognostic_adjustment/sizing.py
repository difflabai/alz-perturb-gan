"""Equal-allocation normal and two-sided t planning under a common residual variance."""

import math
from scipy.stats import nct, norm, t

ZSUM = norm.ppf(0.975) + norm.ppf(0.8)


def normal_count(variance_sum, difference):
    return ZSUM**2 * variance_sum / difference**2


def t_count(variance_sum, difference):
    if variance_sum <= 0 or difference <= 0:
        raise ValueError("Expected positive variance and planning difference")

    def power(n):
        df = 2 * n - 2
        cutoff = t.ppf(0.975, df)
        noncentrality = difference * math.sqrt(n / variance_sum)
        return nct.cdf(-cutoff, df, noncentrality) + nct.sf(cutoff, df, noncentrality)

    low, high = 1, max(2, math.ceil(normal_count(variance_sum, difference)))
    while power(high) < 0.8:
        high *= 2
    while high - low > 1:
        mid = (low + high) // 2
        if power(mid) >= 0.8:
            high = mid
        else:
            low = mid
    return high
