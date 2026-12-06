"""Newcombe score interval for a difference between two independent proportions."""

from math import hypot

from scipy.stats import binomtest


def risk_difference(active_events, active_n, comparator_events, comparator_n):
    a = active_events / active_n
    b = comparator_events / comparator_n
    alo, ahi = binomtest(active_events, active_n).proportion_ci(method="wilson")
    blo, bhi = binomtest(comparator_events, comparator_n).proportion_ci(method="wilson")
    return a - b, a - b - hypot(a - alo, bhi - b), a - b + hypot(ahi - a, b - blo)
