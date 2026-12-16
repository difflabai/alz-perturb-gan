"""Account for each drug without imputing a dose or a missing gene measurement."""

import argparse
from collections import defaultdict
from itertools import product
from math import isfinite

import pandas as pd

from archive_io import check_lock, emit, level_rows, read, study
from summarize import VARIANTS

TISSUE = {"copd": ["airway"], "osteo": ["immune"], "alz": ["neural", "peripheral"]}
LEVEL = [
    "key",
    "name",
    "study",
    "result",
    "gap",
    "reference",
    "free_peak_min_uM",
    "free_peak_max_uM",
]


def roster():
    current = read("../parent_levels/current.csv")
    current["study"] = study()
    c = current[LEVEL].copy()
    if not c.key.is_unique:
        raise ValueError("duplicate drug")
    c["material"] = ~c.gap.eq("material")
    c["positive"] = (
        c.material & c.free_peak_min_uM.gt(0) & ~c.reference.eq("total upper bound")
    )
    return c


def queries(c):
    # All original pair decisions and all estimates which change the selected pair.
    pair = read("../parent_levels/pairs.csv")
    if pair.loc[pair["first"].eq(1), "key"].duplicated().any():
        raise ValueError("first")
    pair["kind"] = pair["first"].map({1: "existing", 0: "alternate"})
    pair = pair.rename(
        columns={
            "higher_uM": "high_uM",
            "lower_uM": "low_uM",
            "result": "prior_outcome",
        }
    )
    earlier = read("../extended/concentrations.csv.gz")
    for side in ("high", "low"):
        dose = side + "_uM"
        anchors = earlier[["key", "pert_dose", "anchor", "growth"]].rename(
            columns={
                "pert_dose": dose,
                "anchor": side + "_anchor",
                "growth": side + "_growth",
            }
        )
        pair = pair.merge(anchors, on=["key", dose], how="left", validate="m:1")
        if pair[side + "_growth"].isna().any():
            raise ValueError("old measurement")
    pair["reused"] = pair.high_anchor.notna() & pair.high_anchor.eq(pair.low_anchor)
    pair["growth_data"] = pair.high_growth + " / " + pair.low_growth
    plan = read("../missing_levels/comparisons.csv")
    if not plan.key.is_unique or not plan.missing_gene_readings.eq(2).all():
        raise ValueError("proposals")
    plan["kind"] = "planned"
    plan["growth_data"] = plan.growth_at_both
    plan["prior_outcome"] = "two gene measurements missing"
    plan["reused"] = False
    keep = [
        "key",
        "kind",
        "high_uM",
        "low_uM",
        "prior_outcome",
        "growth_data",
        "reused",
    ]
    z = pd.concat(
        [pair[keep + ["high_anchor", "low_anchor"]], plan[keep]], ignore_index=True
    )
    if (
        z.duplicated(["key", "high_uM", "low_uM"]).any()
        or not z.high_uM.ge(2 * z.low_uM).all()
    ):
        raise ValueError("not distinct")
    q = z.merge(c, on="key", how="left", validate="m:1")
    if not q.positive.all() or not q.high_uM.le(q.free_peak_max_uM).all():
        raise ValueError("old interval")
    if not q[q.kind != "alternate"].eval("high_uM<=free_peak_min_uM").all():
        raise ValueError("outside minimum")
    if set(q.loc[q.kind == "existing", "key"]) != set(
        c.loc[c.result != "Too little data", "key"]
    ):
        raise ValueError("missing pair")
    return q.sort_values(["kind", "name", "high_uM"], ignore_index=True)


def ratio(a, b):
    return max(a / b, b / a)


def nearest(doses, level, fold):
    return min(
        (d for d in doses if ratio(d, level) <= fold),
        key=lambda d: (ratio(d, level), d),
        default=None,
    )


def distinct(doses, h, l, fold):
    hi = [d for d in doses if ratio(d, h) <= fold]
    lo = [d for d in doses if ratio(d, l) <= fold]

    def ranking(t):
        a, b = t
        x, y = ratio(a, h), ratio(b, l)
        return max(x, y), x + y, a, b

    return min(
        ((a, b) for a, b in product(hi, lo) if a >= 2 * b),
        key=ranking,
        default=(None, None),
    )


def highest(doses, limit):
    h = max((v for v in doses if v <= limit), default=None)
    l = max((v for v in doses if h is not None and v * 2 <= h), default=None)
    return h, l


def flag(doses, d):
    if d is None:
        return None
    t = doses[d]
    return t.flag20 if hasattr(t, "flag20") else t.flag


def info(doses, d):
    if d is None:
        return (None,) * 6
    t = doses[d]
    return (
        t.activity if hasattr(t, "activity") else t.reading,
        flag(doses, d),
        getattr(t, "lines", None),
        getattr(t, "low20", None),
        t.wells,
        t.samples,
    )


def label(doses, h, l):
    if h is None and l is None:
        return "no match"
    if h is None or l is None:
        return "one level"
    if h == l:
        return "same level twice"
    return "both"


def inspect(doses, h, l, peak, upper, fold):
    a, b = nearest(doses, h, fold), nearest(doses, l, fold)
    x, y = distinct(doses, h, l, fold)
    matched = label(doses, a, b)
    ds = {d for d in [a, b] if d is not None}
    seen = {d for d in doses if min(ratio(d, h), ratio(d, l)) <= fold}
    two = matched == "both"
    one_or_more = bool(ds)
    alt = x is not None
    v = {
        "tolerance": fold,
        "match": matched,
        "separated": two and a >= 2 * b,
        "fits_low": two and max(ds) <= peak and h <= peak,
        "fits_high": two and max(ds) <= upper and h <= upper,
        "warning": any(flag(doses, d) for d in ds) if one_or_more else None,
        "warnings_nearby": sum(flag(doses, d) for d in seen),
        "nearby": len(seen),
        "distinct_high": x,
        "distinct_low": y,
        "distinct_fits": alt and x <= peak and h <= peak,
        "distinct_warning": flag(doses, x) or flag(doses, y) if alt else None,
    }
    for side, d, u in [("high", a, h), ("low", b, l)]:
        value, bad, n, low, wells, samples = info(doses, d)
        v.update(
            {
                side + "_" + k: r
                for k, r in {
                    "match": d,
                    "ratio": ratio(d, u) if d else None,
                    "reading": value,
                    "warning": bad,
                    "lines": n,
                    "low_lines": low,
                    "wells": wells,
                    "samples": samples,
                }.items()
            }
        )
    return v


def group(frame):
    a = defaultdict(dict)
    for r in frame.itertuples(index=False):
        if r.level in a[r.key] or not isfinite(r.level) or r.level <= 0:
            raise ValueError("multiple values for level")
        a[r.key][r.level] = r
    return a


def tests():
    panel = read("panel.csv.gz")
    rel = read("related.csv.gz")
    for version in VARIANTS:
        z = panel[panel.version.eq(version) & panel.eligible]
        yield {"panel": "common", "aeid": 0, "version": version}, group(z)
    relevant = TISSUE[study()]
    for a in level_rows().itertuples():
        if a.panel not in relevant or not a.use:
            continue
        for version in VARIANTS[:5]:
            yield (
                {"panel": a.panel, "aeid": a.aeid, "version": version},
                group(rel[(rel.aeid == a.aeid) & (rel.version == version)]),
            )


def endpoints(doses, low, high):
    fields = {
        "levels": len(doses),
        "minimum": min(doses, default=None),
        "maximum": max(doses, default=None),
    }
    for side, bound in [("floor", low), ("ceiling", high)]:
        a, b = highest(doses, bound)
        present = b is not None
        fields.update(
            {
                side + "_" + k: v
                for k, v in {
                    "levels": sum(d <= bound for d in doses),
                    "high": a,
                    "low": b,
                    "pair": present,
                    "high_value": info(doses, a)[0],
                    "low_value": info(doses, b)[0],
                    "warning": (flag(doses, a) or flag(doses, b)) if present else None,
                }.items()
            }
        )
    return fields


def targets(c, queries):
    checks = read("../source_check/checked.csv")
    if checks.duplicated(["arm", "key"]).any():
        raise ValueError("group")
    others = defaultdict(list)
    for r in checks.itertuples():
        others[r.key].append(r)
    coverage = []
    measured = []
    alternate = []
    for m, series in tests():
        for r in c.itertuples():
            doses = series.get(r.key, {}) if r.material else {}
            coverage.append(
                dict(
                    key=r.key,
                    **m,
                    **endpoints(doses, r.free_peak_min_uM, r.free_peak_max_uM),
                )
            )
            if m["version"] == "all":
                for s in others[r.key]:
                    alternate.append(
                        dict(
                            name=r.name,
                            key=r.key,
                            arm=s.arm,
                            tier=s.tier,
                            free_low=s.free_min_uM,
                            free_high=s.free_max_uM,
                            **m,
                            **endpoints(doses, s.free_min_uM, s.free_max_uM),
                        )
                    )
        for r in queries.itertuples(index=False):
            doses = series.get(r.key, {})
            for fold in [1.25, 2.0]:
                result = inspect(
                    doses,
                    r.high_uM,
                    r.low_uM,
                    r.free_peak_min_uM,
                    r.free_peak_max_uM,
                    fold,
                )
                measured.append(dict(**r._asdict(), **m, **result))
    return pd.DataFrame(coverage), pd.DataFrame(measured), pd.DataFrame(alternate)


def brief(c, coverage, measured):
    cov = coverage[(coverage.version == "all") & (coverage.panel == "common")]
    frame = c.merge(
        cov.drop(columns=["version", "panel", "aeid"]), on="key", validate="1:1"
    )
    if len(frame) != len(c):
        raise ValueError("missing drugs")
    ids = read("matched.csv")
    frame["identity"] = frame.key.isin(ids.key)
    cols = [
        "key",
        "kind",
        "high_uM",
        "low_uM",
        "match",
        "fits_low",
        "reused",
        "separated",
        "warning",
        "warnings_nearby",
        "high_match",
        "low_match",
        "high_reading",
        "low_reading",
        "high_lines",
        "low_lines",
        "high_low_lines",
        "low_low_lines",
    ]
    selected = measured[
        (measured.panel == "common")
        & (measured.tolerance == 1.25)
        & (measured.kind != "alternate")
    ]
    main = selected[selected.version == "all"][cols]
    frame = frame.merge(main, on="key", how="left", validate="1:1")
    for name in ["well", "strict", "merged lines", "exact"]:
        q = selected[selected.version == name][["key", "match", "warning"]].set_index(
            "key"
        )
        frame = frame.join(
            q.add_prefix(name.replace(" ", "_") + "_"), on="key", validate="1:1"
        )
    return frame.sort_values("name", ignore_index=True)


def run(check):
    check_lock()
    c = roster()
    q = queries(c)
    coverage, measured, other = targets(c, q)
    frame = brief(c, coverage, measured)
    emit("reach.csv.gz", coverage, check)
    emit("alternative.csv", other, check)
    emit("pairs.csv.gz", measured, check)
    emit("coverage.csv", frame, check)
    emit("plans.csv", frame[frame.kind == "planned"], check)
    print(
        study(),
        len(frame),
        int((frame.floor_pair & frame.positive).sum()),
        "within estimate",
    )
    print(frame.dropna(subset=["kind"]).groupby(["kind", "match"]).size())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    run(not ap.parse_args().write)
