"""Separate measured RNA, follow-up readings, plasma references and growth warnings."""

from pathlib import Path

import numpy as np
import pandas as pd

from measurements import digest

ARCHIVE = {
    "exposures": "cfece6eced0a3e10ad95d2d69d7bc4f5cfc19cd1ea848d39e6b72e8f26cd6f9a",
    "growth": "c3c01a5b60c64b5a2e0ef585b8439c7f487d33c5f92d241266d3c73652e49636",
    "levels": "1c0c973f4b7d9c38616de0abc97743b60171aa057876a23a4943ae02b655c1ed",
}


def source(reach, name):
    path = Path(reach) / (name + ".csv.gz")
    if digest(path) != ARCHIVE[name]:
        raise ValueError("Unexpected exposure or growth snapshot")
    return pd.read_csv(path, float_precision="round_trip")


def flag(score, cut):
    return np.where(score.isna(), "unknown", np.where(score > cut, "pass", "fail"))


def growth(measured, levels, lung):
    if (
        not measured.identity.eq("full").all()
        or not measured.screen.eq("PRISM secondary").all()
    ):
        raise ValueError("Mixed viability panel")
    merged = levels[["key", "pert_dose"]].merge(measured, on="key")
    if merged.duplicated(["key", "pert_dose", "anchor"]).any():
        raise ValueError("Multiple growth estimates for one anchor")
    merged["ratio"] = np.maximum(
        merged.anchor / merged.pert_dose, merged.pert_dose / merged.anchor
    )
    matched = merged[merged.ratio <= 2].sort_values(["ratio", "anchor"])
    matched = matched.drop_duplicates(["key", "pert_dose"])
    result = levels.merge(
        matched[["key", "pert_dose", "anchor", "panel", "A549", "lines"]],
        on=["key", "pert_dose"],
        how="left",
        validate="1:1",
    )
    if (result.panel.notna() & result.lines.lt(100)).any():
        raise ValueError("Insufficient cell lines for panel median")
    warning = result.panel.lt(0.8) | (lung & result.A549.lt(0.8))
    known = result.panel.notna() & (result.A549.notna() if lung else True)
    result["growth"] = np.where(warning, "warning", np.where(known, "clear", "unknown"))
    return result


def pair_at_peak(assays, cut):
    a = assays[assays.pert_dose.le(assays.unbound)].sort_values(
        "pert_dose", ascending=False
    )
    best = a.groupby("key").pert_dose.transform("max")
    next_level = a[a.pert_dose.le(0.5 * best)]
    fields = ["key", "pert_dose", "score", "growth", "anchor", "panel", "A549", "lines"]
    high = a.drop_duplicates("key")[fields].set_index("key").add_prefix("high_")
    low = next_level.drop_duplicates("key")[fields].set_index("key").add_prefix("low_")
    pairs = high.join(low, how="left")
    pairs["paired_score"] = pairs[["high_score", "low_score"]].min(axis=1, skipna=False)
    pairs["pair"] = flag(pairs.paired_score, cut)
    either = (pairs.high_growth == "warning") | (pairs.low_growth == "warning")
    both = (pairs.high_growth == "clear") & (pairs.low_growth == "clear")
    pairs["pair_growth"] = np.where(
        either, "warning", np.where(both, "clear", "unknown")
    )
    return pairs.reset_index()


def followup(study, reach, t, cut):
    pk = source(reach, "exposures")
    pk = pk[pk.panel.eq("rna") & pk.study.eq(study)]
    coverage = pk[["key", "full", "unbound", "total", "status"]]
    if not coverage.key.is_unique:
        raise ValueError("Repeated plasma reference")
    t = t.merge(coverage, on="key", validate="1:1", how="left")
    # A standardized plasma parent can differ from the deposited structure.
    # Never attribute an exposure to a different identity or silently lose a row.
    if t.full.isna().any():
        raise ValueError("Missing exposure record")
    different = t.full.ne(t.inchikey)
    if (different & (t.unbound.notna() | t.total.notna() | t.role.eq("listed"))).any():
        raise ValueError("Different exposure identity")
    t.loc[different, "status"] = "different parent, no exposure assigned"
    levels = source(reach, "levels")
    levels = levels.loc[
        levels.study.eq(study) & levels.key.isin(t.key),
        ["key", "pert_dose", "score", "records", "observed"],
    ]
    if (
        levels.duplicated(["key", "pert_dose"]).any()
        or (levels.pert_dose <= 0).any()
        or (levels.score.notna() & (levels.records != levels.observed)).any()
    ):
        raise ValueError("Incomplete concentration records")
    a = growth(source(reach, "growth"), levels, study == "copd")
    a = a.merge(coverage[["key", "unbound"]], on="key", validate="m:1")
    a["outcome"] = flag(a.score, cut)
    indexed = a[a.pert_dose == 10].set_index("key").reindex(t.key)
    np.testing.assert_allclose(
        indexed.score, t.target, atol=1e-12, rtol=1e-10, equal_nan=True
    )
    t["growth_10"] = indexed.growth.to_numpy()
    t["panel_10"] = indexed.panel.to_numpy()
    t["a549_10"] = indexed.A549.to_numpy()
    pairs = pair_at_peak(a, cut)
    t = t.merge(pairs, on="key", how="left", validate="1:1")
    for col in ["pair", "pair_growth", "high_growth", "low_growth"]:
        t[col] = t[col].fillna("unknown")
    t["exposure"] = np.select(
        [
            t.unbound.isna(),
            t.high_pert_dose.isna(),
            t.low_pert_dose.isna(),
            t.pair.eq("unknown"),
            t.pair.eq("fail"),
            t.pair_growth.eq("warning"),
            t.pair_growth.eq("unknown"),
        ],
        [
            "no peak",
            "no level",
            "one level",
            "incomplete",
            "RNA miss",
            "growth warning",
            "growth missing",
        ],
        default="both clear",
    )
    t["both_doses"] = t[["target", "lower"]].min(axis=1, skipna=False)
    t["two_doses"] = flag(t.both_doses, cut)
    t["two_times"] = flag(t[["target", "early"]].min(axis=1, skipna=False), cut)
    return t, a
