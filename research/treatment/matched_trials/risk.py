"""Keep simultaneous assignment groups distinct. No synthesis of incidental reports."""

from __future__ import annotations

import math

from analysis_core import Z, write


def wilson(events, n):
    if not 0 <= events <= n or not n:
        raise ValueError("Invalid numerator or denominator")
    centre = (events + Z**2 / 2) / (n + Z**2)
    half = Z * math.sqrt(events * (1 - events / n) + Z**2 / 4) / (n + Z**2)
    return max(0.0, centre - half), min(1.0, centre + half)


def difference(a, n, b, m):
    """Newcombe method 10, two independent Wilson limits without continuity correction."""
    x, y = a / n, b / m
    lx, ux = wilson(a, n)
    ly, uy = wilson(b, m)
    return x - y, x - y - math.hypot(x - lx, uy - y), x - y + math.hypot(ux - x, y - ly)


def risk_bounds(rows):
    by_key = {(x["trial"], x["family"], x["category"], x["strength"]): x for x in rows}
    out = []
    for (t, family, kind, strength), a in by_key.items():
        if strength not in ("2 mg", "8 mg"):
            continue
        b = by_key[t, family, kind, "placebo"]
        low = high = ""
        if a["terms"] and b["terms"]:
            low = a["minimum"] / a["at_risk"] - b["maximum"] / b["at_risk"]
            high = a["maximum"] / a["at_risk"] - b["minimum"] / b["at_risk"]
            assert low <= high
        out.append(
            {
                "trial": t,
                "category": kind,
                "family": family,
                "strength": strength,
                "lowest_possible_difference": low,
                "highest_possible_difference": high,
            }
        )
    write("ranges.csv", out)
