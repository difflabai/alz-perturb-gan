"""Audit reused growth measurements and screen disagreements without changing picks."""

import sys
from itertools import product

import numpy as np
import pandas as pd

from fixed import ROOT, STUDY, emit

sys.path.insert(0, str(ROOT / "growth_panels"))
import panels as gp


def distinct(samples, low, high):
    candidates = []
    for a, b in product(samples, repeat=2):
        if a["dose"] >= b["dose"]:
            continue
        x, y = gp.ratio(a["dose"], low), gp.ratio(b["dose"], high)
        if max(x, y) > 2 or gp.MISSING_LEVEL in {gp.observed(a), gp.observed(b)}:
            continue
        candidates.append(
            (
                max(x, y),
                x * y,
                a["dose"],
                b["dose"],
                gp.merge_states([gp.observed(a), gp.observed(b)]),
            )
        )
    return min(candidates, default=(np.nan, np.nan, np.nan, np.nan, gp.MISSING_LEVEL))


def audit(u, check):
    if gp.SITE != STUDY:
        raise ValueError("Panel")
    _, raw = gp.load()
    rows = []
    conflicts = []
    for t in u.itertuples():
        samples = raw[t.key]
        info = {"key": t.key, "name": t.name, "low_uM": t.low, "high_uM": t.high}
        for m in gp.match(info, samples):
            s = m["screen"]
            _, _, a, b, decision = distinct(samples[s], t.low, t.high)
            rows.append(
                {
                    **m,
                    "distinct_low": a,
                    "distinct_high": b,
                    "distinct_decision": decision,
                }
            )
        for label in ["low", "high"]:
            for v in gp.conflicts(samples, getattr(t, label)):
                conflicts.append({**info, "side": label, **v})
    x = pd.DataFrame(rows)
    warn = pd.DataFrame(conflicts)
    primary = x[x.screen.eq(gp.PRISM)]
    if not primary.key.reset_index(drop=True).equals(u.key) or len(x) != len(u) * 5:
        raise ValueError("Panel size")
    for side in ["low", "high"]:
        a = primary[side + "_match"].to_numpy()
        b = u[side + "_anchor"].to_numpy()
        # Source only contains eligible panel values at 100 or more lines.
        known = u[side + "_growth"].ne("unknown")
        np.testing.assert_allclose(a[known], b[known], atol=0, rtol=0, equal_nan=True)
    emit("growth.csv.gz", x, check)
    emit("warnings.csv.gz", warn, check)
    u = u.copy()
    u["nearest_call"] = u.growth
    u["same_reading"] = u.low_anchor.notna() & u.low_anchor.eq(u.high_anchor)
    u["reused_clear"] = u.same_reading & u.nearest_call.eq("clear")
    u["growth"] = u.nearest_call.mask(u.reused_clear, "unknown")
    u["distinct_screens"] = u.key.map(
        x.distinct_decision.ne(gp.MISSING_LEVEL).groupby(x.key).sum()
    )
    u["distinct_clear"] = u.key.map(
        x.distinct_decision.eq(gp.KEPT).groupby(x.key).sum()
    )
    u["nearby_warning"] = u.key.isin(warn.key)
    u["extra_clear"] = u.distinct_clear.gt(0) & ~u.nearby_warning
    u["two_screens"] = u.distinct_clear.ge(2) & ~u.nearby_warning
    if (u.growth.eq("clear") & u.same_reading).any() or not u.loc[
        u.growth.eq("clear"), "distinct_clear"
    ].ge(1).all():
        raise ValueError("Duplicate evidence")
    print(
        "Reused, reused clear, two readings from one or more screens without warning, two screens",
        int(u.same_reading.sum()),
        int(u.reused_clear.sum()),
        int(u.extra_clear.sum()),
        int(u.two_screens.sum()),
    )
    return u
