"""Minimum numbers of extra levels. All amounts in this calculation are exact fractions."""

from fractions import Fraction
from itertools import pairwise

from windows import select

BLOCKED = "blocked"


def rational(v):
    return Fraction(str(v))


def one_interval(doses, good, limit):
    """Best-case additions for a single limit. A new observation is assumed favorable."""
    high, low = select(doses, limit)
    if high in good and low in good:
        return 0
    if high in good and (low is None or 2 * low < high):
        return 1
    if high == limit:
        return BLOCKED
    # An added high D must exceed high. A retained lower reading d must
    # satisfy 2*d <= D < 2*next(d), as well as D <= limit.
    for d in good:
        if 2 * d > limit:
            continue
        nxt = min((v for v in doses if v > d), default=limit + 1)
        if high < 2 * nxt:
            return 1
    # Choose an upper level in the non-empty interval (high,limit]
    # avoiding finitely many doubles, then add the new lower at half.
    return 2


def supported(doses, good, ranges, added=(), fixed=False):
    """Test a witness for every limit in a union of closed intervals."""
    if set(added) & doses or len(set(added)) != len(added):
        return False
    measured = doses | set(added)
    ok = good | set(added)
    choices = set()
    for a, b in ranges:
        limits = {a} | {x for x in measured if a < x <= b}
        for limit in limits:
            pair = select(measured, limit)
            if not all(d in ok for d in pair):
                return False
            choices.add(pair)
    return not fixed or len(choices) == 1


def additional(doses, good, ranges, cap=10):
    """Return counts for one shared pair, allowing different pairs, and the lower limit."""
    if not ranges or min(a for a, b in ranges) <= 0 or any(b < a for a, b in ranges):
        raise ValueError("Need positive supported limits")
    if not good <= doses or None in good or any(d <= 0 for d in doses):
        raise ValueError("Bad measurements")
    if cap is not None:
        if cap <= 0 or any(d > cap for d in doses):
            raise ValueError("Unexpected level")
        limits = [(min(a, cap), min(b, cap)) for a, b in ranges]
    else:
        limits = ranges
    lo = min(a for a, b in limits)
    hi = max(b for a, b in limits)
    base = one_interval(doses, good, lo)
    switches = {x for x in doses if lo < x <= hi}
    if not switches or base == BLOCKED:
        return (base, base, base)
    if good == doses:
        # In the all-good case any valid pair at the low limit guarantees
        # a pair at every higher limit. Its selected members can change.
        return (BLOCKED, base, base)
    if any(x not in good and any(a <= x <= b for a, b in limits) for x in switches):
        return (BLOCKED, BLOCKED, base)
    # This branch is tailored to the observed gaps. Do not generalize it
    # to drugs with favorable existing readings or multiple switches.
    if len(switches) != 1 or any(x <= hi for x in good):
        raise ValueError("Review more complex evidence before extrapolating")
    (x,) = switches
    ceiling = min(a for a, b in limits if a > x)
    if base != 2 or not x < ceiling:
        raise ValueError("Check lower count")
    # x replaces either of the two additions below lo. When it is not a
    # supported limit, try one more level strictly above it. Never credit
    # the lower bound without a concrete witness.
    measured = {d for d in doses if d <= hi}
    for upper in [ceiling, (x + ceiling) / 2, (3 * x + ceiling) / 4]:
        old = max((v for v in measured if v <= lo), default=0)
        for high in [lo, (old + lo) / 2, (old + 3 * lo) / 4]:
            for low in [high / 2, high / 3, high / 4]:
                if supported(doses, good, limits, (low, high, upper)):
                    return (BLOCKED, 3, base)
    raise ValueError("Three levels not certified")


def cost(doses, good, ranges, cap=10):
    """Cache-friendly public interface for observations stored as numbers or strings."""
    d = {rational(v) for v in doses}
    g = {rational(v) for v in good}
    return additional(d, g, [(rational(a), rational(b)) for a, b in ranges], cap)


def brute_single(doses, good, limit):
    # Independent boundary check. Enumerate every interval where a new dose
    # can change identity, order or a twofold comparison with an existing one.
    old = {rational(v) for v in doses}
    pos = {rational(v) for v in good}
    t = rational(limit)
    before = {d for d in old if d <= t}

    def passes(extra):
        series = sorted(before | set(extra))
        if not series:
            return False
        largest = series[-1]
        fit = [v for v in series if 2 * v <= largest]
        return bool(fit) and {fit[-1], largest} <= (pos | set(extra))

    if passes([]):
        return 0
    bounds = sorted(
        {rational(0), t} | {v for d in before for v in [d / 2, d, 2 * d] if v < t}
    )
    candidates = [(a + b) / 2 for a, b in pairwise(bounds)] + bounds[1:]
    if any(passes([c]) for c in candidates if c not in old):
        return 1
    if t in before:
        return BLOCKED
    # Pick two new doses h and h/2. Test rather than assume both positions.
    for h in candidates:
        if h not in old and h / 2 not in old and passes([h, h / 2]):
            return 2
    raise AssertionError("Check the boundary set")
