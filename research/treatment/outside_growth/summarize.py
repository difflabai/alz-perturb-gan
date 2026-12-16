"""Summarize wells within samples and samples within tests. Never pool tissues."""

import argparse

import numpy as np
import pandas as pd

from archive_io import check_lock, emit, level_rows, read

VARIANTS = [
    "all",
    "exact",
    "well",
    "reviewed",
    "strict",
    "merged lines",
    "no named co-treatment",
    "agonist",
    "antagonist",
    "other",
]


def records():
    assays = level_rows()
    controls = read("controls.csv")
    if not set(controls.aeid) == set(assays.loc[assays.panel == "common", "aeid"]):
        raise ValueError("control coverage")
    good = set(controls.loc[controls.keep, "aeid"])
    f = (
        read("readings.csv.gz")
        .merge(read("samples.csv.gz"), on="spid", validate="m:1")
        .merge(assays, on="aeid", validate="m:1")
    )
    if (
        f.duplicated(["spid", "level", "aeid"]).any()
        or f.qc.eq("caution").any()
        or f.studies.isna().any()
        or not f.use.all()
    ):
        raise ValueError("ineligible records")
    if not np.isfinite(f.reading).all() or not f.level.gt(0).all():
        raise ValueError("missing signal")
    if not f.lo.le(f.reading).all() or not f.hi.ge(f.reading).all():
        raise ValueError("median")
    if not f.groupby("aeid").documented.nunique().eq(1).all():
        raise ValueError("wells")
    f = f[(f.panel != "common") | f.aeid.isin(good)].copy()
    f["background"] = np.select(
        [
            f.endpoint.str.contains("antagonist", case=False),
            f.endpoint.str.contains("agonist", case=False),
        ],
        ["antagonist", "agonist"],
        default="other",
    )
    return f


def select(f, version):
    if version == "exact":
        return f[f.match == "exact"]
    if version == "well":
        return f[f.documented]
    if version == "reviewed":
        return f[f.qc == "pass"]
    if version == "strict":
        return f[f.documented & (f.qc == "pass") & (f.match == "exact")]
    if version == "no named co-treatment":
        return f[~f.endpoint.str.contains("Antagonist|Nilutamide|R1881", case=False)]
    if version in ["agonist", "antagonist", "other"]:
        return f[f.background == version]
    if version not in ["all", "merged lines"]:
        raise ValueError(version)
    return f


def assays(f):
    k = ["panel", "key", "level", "cell", "aeid"]
    q = f.groupby(k, as_index=False).agg(
        reading=("reading", "median"),
        samples=("stem", "nunique"),
        wells=("wells", "sum"),
        min_sample=("reading", "min"),
        max_sample=("reading", "max"),
        documented=("documented", "all"),
        match_exact=("match", lambda x: bool((x == "exact").all())),
        reviewed=("qc", lambda x: bool((x == "pass").all())),
    )
    return q


def common(f, version):
    subset = select(f[f.panel == "common"], version)
    q = subset.groupby(["key", "level", "cell", "aeid"], as_index=False).agg(
        reading=("reading", "median"),
        wells=("wells", "sum"),
        samples=("stem", "nunique"),
    )
    if version == "merged lines":
        q.loc[q.cell.str.contains("HEK293", case=False), "cell"] = "HEK293"
    k = ["key", "level"]
    lines = q.groupby(k + ["cell"], as_index=False).agg(
        activity=("reading", "median"),
        endpoints=("aeid", "size"),
        wells=("wells", "sum"),
        repeat_samples=("samples", "max"),
        minimum=("reading", "min"),
        maximum=("reading", "max"),
    )
    for n in [10, 20, 30]:
        lines[f"low{n}"] = lines.activity.lt(-n)
    summary = lines.groupby(k, as_index=False).agg(
        lines=("cell", "size"),
        activity=("activity", "median"),
        wells=("wells", "sum"),
        endpoints=("endpoints", "sum"),
        min_line=("activity", "min"),
        max_line=("activity", "max"),
        low10=("low10", "sum"),
        low20=("low20", "sum"),
        low30=("low30", "sum"),
        repeat_samples=("repeat_samples", "max"),
    )
    sample = subset.groupby(k).stem.nunique().reset_index(name="samples")
    summary = summary.merge(sample, on=k, validate="1:1")
    summary["spread"] = summary.max_line - summary.min_line
    summary["eligible"] = summary.lines.ge(3)
    for n in [10, 20, 30]:
        summary[f"flag{n}"] = summary.activity.lt(-n) & summary.eligible
    summary["majority"] = (
        summary.low20.mul(3).ge(summary.lines.mul(2)) & summary.eligible
    )
    summary["mixed"] = summary.low20.gt(0) & summary.low20.lt(summary.lines)
    summary["version"] = version
    return lines, summary.sort_values(k, ignore_index=True)


def run(check):
    check_lock()
    f = records()
    summaries = []
    related = []
    for version in VARIANTS:
        lines, q = common(f, version)
        summaries.append(q)
        if version == "all":
            emit("lines.csv.gz", lines, check)
        if version in ["all", "exact", "well", "reviewed", "strict"]:
            ref = assays(select(f[f.panel != "common"], version))
            ref["flag"] = ref.reading.lt(80)
            ref["version"] = version
            related.append(ref)
    c = pd.concat(summaries, ignore_index=True)
    t = pd.concat(related, ignore_index=True)
    emit("panel.csv.gz", c, check)
    emit("related.csv.gz", t, check)
    print(
        c[c.eligible]
        .groupby("version")
        .agg(levels=("key", "size"), drugs=("key", "nunique"), flags=("flag20", "sum"))
    )
    print(
        t[t.version == "all"]
        .groupby("panel")
        .agg(levels=("key", "size"), drugs=("key", "nunique"), flags=("flag", "sum"))
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    run(not ap.parse_args().write)
