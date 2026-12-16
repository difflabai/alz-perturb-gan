"""Exploratory accounting of shared growth references in the lower-level panel."""

from itertools import combinations

import pandas as pd

from matched import HERE, LOW, e, read, save


def matches(data):
    for k, t in data.groupby("key"):
        for a, b in combinations(t.sort_values("level").itertuples(), 2):
            if a.level * 2 > b.level:
                continue
            fold = max(
                x for r in [a, b] for x in (r.anchor / r.level, r.level / r.anchor)
            )
            if fold > 2:
                raise ValueError("Unmatched growth")
            yield {
                "key": k,
                "name": b.name,
                "limit": b.limit,
                "low": a.level,
                "high": b.level,
                "low_growth_uM": a.anchor,
                "high_growth_uM": b.anchor,
                "same_growth": a.anchor == b.anchor,
                "both_clear_separate": b.anchor >= 2 * a.anchor and b.anchor <= b.limit,
                "within_1.25": fold <= 1.25,
                "both_repeat": a.hit and b.hit,
            }


def run(check):
    h = read(HERE / "levels.csv")
    h = h[(h.task == LOW) & (h.covered == "True")].copy()
    p = read("plasma_review/current.csv", ["key", "free_peak_min_uM"]).rename(
        columns={"free_peak_min_uM": "limit"}
    )
    clear = h[h.growth == "clear"].merge(p, on="key", validate="m:1")
    clear["limit"] = clear.limit.astype(float)
    clear["anchor"] = clear.growth_level.astype(float)
    if not (clear.level <= clear.limit).all() or not (clear.anchor > 0).all():
        raise ValueError("Growth or peak")
    t = pd.DataFrame(matches(clear))
    save("shared_growth.csv", t, check)
    close = t[t.both_clear_separate & t["within_1.25"]]
    result = {
        "in_range_levels": len(h),
        "in_range_drugs": h.key.nunique(),
        "clear_levels": len(clear),
        "clear_drugs": clear.key.nunique(),
        "unique_growth": clear.groupby(["key", "anchor"]).ngroups,
        "eligible": t.key.nunique(),
        "any_pair": len(t),
        "same": int(t.same_growth.sum()),
        "drugs_with_reuse": t[t.same_growth].key.nunique(),
        "distinct": t[~t.same_growth].key.nunique(),
        "both_in_range": t[t.both_clear_separate].key.nunique(),
        "close": close.key.nunique(),
        "changes": int(t.both_repeat.sum()),
        "changes_distinct": int((t.both_repeat & ~t.same_growth).sum()),
    }
    e.public(HERE / "growth_counts.json", result, check)
    print(e.STUDY, result)


if __name__ == "__main__":
    run(e.checkarg())
