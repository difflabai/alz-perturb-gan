"""Judge the value of the matched cell lines using measured target pairs."""

import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from register import HERE, ROOT, STUDY, highest, match, output, read, write

PATTERNS = {"direct": "measured", "separate": "ParticleGAN"}
CUTOFF = json.loads((ROOT / "repurpose/freeze.json").read_text())["cutoff"]
COLS = ["key", "name", "focus", "kind"]
NEIGHBORS = 3


def lookup(data):
    out = {}
    for row in data.itertuples():
        out.setdefault(row.key, {})[row.pert_dose] = (row.direct, row.separate)
    return out


def join_lines():
    levels = read(HERE / "readings.csv.gz")
    a = read(HERE / "matched.csv")
    expected = len(a)
    for tag in ["high", "low"]:
        base = ["key", "cell_iname", "exclude", tag]
        source = levels.rename(columns={"pert_dose": tag})
        source = source.rename(
            columns={k: tag + "_" + k for k in source if k not in base}
        )
        a = a.merge(source, on=base, validate="m:1", how="left")
    if (
        len(a) != expected
        or a[
            [
                "high_direct",
                "low_direct",
                "high_separate",
                "low_separate",
                "high_growth",
                "low_growth",
            ]
        ]
        .isna()
        .any()
        .any()
    ):
        raise ValueError("Missing side of pair")
    warn = (a.high_growth == "warning") | (a.low_growth == "warning")
    clear = (a.high_growth == "clear") & (a.low_growth == "clear")
    a["growth"] = np.select([warn, clear], ["warning", "clear"], default="unknown")
    for pat in PATTERNS:
        a["pair_" + pat] = np.minimum(a["high_" + pat], a["low_" + pat])
        a["pass_" + pat] = a["pair_" + pat].gt(CUTOFF)
        a["both_" + pat] = a["pass_" + pat] & clear
    return a


def summarize_lines(a):
    rows = []
    for key, frame in a.groupby(COLS, sort=True):
        n = len(frame)
        entry = {**dict(zip(COLS, key, strict=True)), "lines": n}
        for g in ["clear", "warning", "unknown"]:
            entry["growth_" + g] = int(frame.growth.eq(g).sum())
        for pat in PATTERNS:
            for tag in ["high", "low", "pair"]:
                entry[tag + "_" + pat] = float(frame[tag + "_" + pat].median())
            for tag in ["pass", "both"]:
                entry[tag + "_" + pat] = int(frame[tag + "_" + pat].sum())
        entry["review"] = bool(
            n >= NEIGHBORS and min(entry["both_" + p] for p in PATTERNS) > n / 2
        )
        rows.append(entry)
    return pd.DataFrame(rows)


def paired_truth(t, hi, lo):
    values = np.array([t[hi], t[lo]])
    return np.min(values, axis=0)


def fallback_values(development):
    results = []
    for levels in development.values():
        pair = highest(list(levels))
        if pair:
            results.append(paired_truth(levels, *pair))
    assert len(results) >= 10
    return np.median(np.array(results), axis=0), len(results)


def local(development, hi, lo, default):
    results = []
    for levels in development.values():
        pair = match(list(levels), hi, lo)
        if pair:
            results.append(paired_truth(levels, *pair))
    return (np.median(results, axis=0) if len(results) >= 10 else default), len(results)


def compare(summary):
    t = read(ROOT / "extended/signals.csv.gz")
    dev = read(ROOT / "repurpose/universe.csv")
    ids = set(dev.key[dev.role.eq("fit")])
    clusters = read(HERE / "families.csv").set_index("key")
    plan = read(HERE / "plan.csv")
    assert clusters.loc[plan.key, "protected"].all()
    allowed = clusters.index[~clusters.protected & clusters.index.isin(ids)]
    train = lookup(t[t.key.isin(allowed)])
    assert set(train) == set(allowed)
    assert set(clusters.loc[allowed, "cluster"]).isdisjoint(
        clusters.loc[plan.key, "cluster"]
    )
    actual = lookup(t[t.key.isin(plan.key)])
    default, count = fallback_values(train)
    common = summary[summary.focus.eq("observed")].merge(
        plan[["key", "peak", "high", "low"]], on="key", validate="m:1"
    )
    frozen = read(ROOT / "levels/predictions.csv.gz")
    old = frozen[frozen.role.eq("listed")].set_index(["key", "level"])
    methods = [
        "ParticleGAN",
        "Best component",
        "Ridge stack",
        "CellGemma drug",
        "CellGemma measured",
        "CellGemma generated",
    ]
    if "ParticleGAN repeat" in frozen:
        methods.append("ParticleGAN repeat")
    out = []
    for r in common.itertuples():
        levels = actual[r.key]
        assert highest([v for v in levels if v <= r.peak]) == (r.high, r.low)
        truth = paired_truth(levels, r.high, r.low)
        base, n = local(train, r.high, r.low, default)
        item = {
            "key": r.key,
            "name": r.name,
            "kind": r.kind,
            "cluster": clusters.loc[r.key, "cluster"],
            "lines": r.lines,
            "high": r.high,
            "low": r.low,
            "training_pairs": n,
        }
        for i, k in enumerate(PATTERNS):
            item.update(
                {
                    k + "_actual": truth[i],
                    k + "_expected": getattr(r, "pair_" + k),
                    k + "_baseline": base[i],
                }
            )
            for tag in ["high", "low"]:
                item[k + "_" + tag + "_actual"] = levels[getattr(r, tag)][i]
                item[k + "_" + tag + "_expected"] = getattr(r, tag + "_" + k)
        eligible = bool(
            r.high < 10 and (r.key, r.high) in old.index and (r.key, r.low) in old.index
        )
        item["frozen_available"] = eligible
        for name in methods:
            item[name] = (
                min(old.loc[(r.key, r.high), name], old.loc[(r.key, r.low), name])
                if eligible
                else np.nan
            )
        out.append(item)
    return (
        pd.DataFrame(out),
        {
            "training_drugs": len(allowed),
            "fallback_pairs": count,
            "fallback_direct": float(default[0]),
            "fallback_separate": float(default[1]),
        },
        methods,
    )


def confusion(actual, forecast):
    yes = actual > CUTOFF
    pos = forecast > CUTOFF
    return {
        "hits": int((yes & pos).sum()),
        "false_alarms": int((~yes & pos).sum()),
        "missed": int((yes & ~pos).sum()),
        "correct_misses": int((~yes & ~pos).sum()),
    }


def interval(err, groups):
    # Copy every drug belonging to each sampled family, preserving multiplicity.
    index, codes = np.unique(groups, return_inverse=True)
    per = np.bincount(codes, weights=err)
    sizes = np.bincount(codes)
    rng = np.random.default_rng(1512)
    draws = rng.integers(len(index), size=(2000, len(index)))
    sampled = per[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return np.percentile(sampled, [2.5, 97.5])


def evaluate(common, methods):
    results = []

    def run(tag, source, pat="direct", method="median", field=None, level="pair"):
        if source.empty:
            return
        k = pat + "_" + ("" if level == "pair" else level + "_")
        actual = source[k + "actual"].to_numpy()
        guess = source[field or k + "expected"].to_numpy()
        if method == "zero":
            guess = np.zeros(len(source))
        if not np.isfinite(guess).all():
            raise ValueError("Missing prediction")
        flags = confusion(actual, guess)
        residual = abs(guess - actual)
        row = {
            "set": tag,
            "pattern": pat,
            "level": level,
            "method": method,
            "drugs": len(source),
            "families": source.cluster.nunique(),
            **flags,
            "mae": residual.mean(),
            "rho": spearmanr(guess, actual).statistic
            if min(len(np.unique(guess)), len(np.unique(actual))) > 1
            else np.nan,
        }
        if level == "pair":
            baseerr = abs(source[pat + "_baseline"].to_numpy() - actual)
            diff = residual - baseerr
            low, high = interval(diff, source.cluster)
            enough = (
                flags["hits"] + flags["false_alarms"] >= 5
                and flags["hits"] + flags["missed"] >= 5
                and flags["hits"] >= max(flags["false_alarms"], flags["missed"])
            )
            row.update(
                {
                    "base_mae": baseerr.mean(),
                    "difference": diff.mean(),
                    "lower": low,
                    "upper": high,
                    "passes_rule": bool(
                        enough and residual.mean() <= 0.9 * baseerr.mean() and high < 0
                    ),
                }
            )
        results.append(row)

    x = common.loc[common.kind.eq("near")]
    q = x[x.lines >= NEIGHBORS]
    for pat in PATTERNS:
        run("primary", q, pat)
        run("primary", q, pat, "development", pat + "_baseline")
        run("primary", q, pat, "zero")
        for tag in ["high", "low"]:
            run("primary", q, pat, level=tag)
        run("one or more", x, pat)
        run(
            "separate projects",
            common[common.kind.eq("distinct") & common.lines.ge(NEIGHBORS)],
            pat,
        )
    same = q[q.frozen_available]
    run("earlier model subset", same)
    for method in methods:
        run("earlier model subset", same, "direct", method, method)
    return pd.DataFrame(results)


def coverage(summary):
    a = read(HERE / "plan.csv")
    gap = a[a.focus != "observed"].copy()
    for kind in ["any", "near"]:
        out = summary[summary.kind.eq(kind)]
        out = out.drop(columns=["name", "focus", "kind"])
        gap = gap.merge(
            out.set_index("key").add_prefix(kind + "_"),
            on="key",
            how="left",
            validate="1:1",
        )
    for kind, counts in [("any", "lines_any"), ("near", "lines_matched")]:
        np.testing.assert_array_equal(gap[kind + "_lines"].fillna(0), gap[counts])
    return gap.sort_values("name")


def run(check):
    a = join_lines()
    summary = summarize_lines(a)
    common, info, methods = compare(summary)
    outcomes = evaluate(common, methods)
    gaps = coverage(summary)
    info.update(
        {
            "study": STUDY,
            "threshold": CUTOFF,
            "primary_passed": bool(outcomes.iloc[0].passes_rule),
            "num_target_pairs": int(read(HERE / "plan.csv").focus.eq("observed").sum()),
            "unique_source_lines": a.cell_iname.nunique(),
            "individual_signature_ids": len(read(HERE / "sources.csv.gz")),
            "gaps": dict(Counter(gaps.focus)),
            "any_pair": int(gaps.lines_any.gt(0).sum()),
            "growth_plans_matched": int(gaps.lines_matched.gt(0).sum()),
            "broad_review": sorted(gaps.loc[gaps.any_review.eq(True), "name"]),
            "planned_review": sorted(gaps.loc[gaps.near_review.eq(True), "name"]),
        }
    )
    for name, table in [
        ("lines.csv.gz", a),
        ("paired.csv", summary),
        ("comparison.csv", common),
        ("performance.csv", outcomes),
        ("missing.csv", gaps),
    ]:
        write(HERE / name, table, check)
    output(
        HERE / "summary.json",
        (
            json.dumps(info, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
        ).encode(),
        check,
    )
    print(
        STUDY,
        len(common),
        info["broad_review"],
        info["planned_review"],
        outcomes.iloc[0].to_dict(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)
