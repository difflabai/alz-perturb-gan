"""Require the same samples, assays and cell lines for a pair of ATP checks."""

import argparse
from collections import defaultdict
from itertools import product
from statistics import median
from typing import NamedTuple

import pandas as pd

from archive_io import check_lock, emit, read
from bridge import group, queries, ratio, roster
from summarize import records, select

VERSIONS = ["all", "strict"]


def line(name):
    return "HEK293" if "HEK293" in name.upper() else name


def groups():
    observations = records()
    subset = observations[observations.panel == "common"]
    for mode in VERSIONS:
        by_key = defaultdict(lambda: defaultdict(dict))
        for r in select(subset, mode).itertuples(index=False):
            a = by_key[r.key][r.level]
            code = (r.spid, r.aeid, line(r.cell))
            if code in a:
                raise ValueError("duplicate sample")
            a[code] = r.reading
        yield mode, by_key


def align(high, low):
    # The sample subset can differ by endpoint but must be common across levels.
    raw = defaultdict(list)
    for code in sorted(high.keys() & low.keys()):
        _spid, aeid, cell = code
        raw[cell, aeid].append(code)
    rows = defaultdict(list)
    for (cell, aeid), codes in raw.items():
        x, y = (median(t[k] for k in codes) for t in (high, low))
        rows[cell].append((aeid, x, y, len(codes)))
    return [
        {
            "cell": name,
            "assays": len(data),
            "codes": sum(t[3] for t in data),
            "endpoints": "|".join(str(t[0]) for t in sorted(data)),
            "high": median(t[1] for t in data),
            "low": median(t[2] for t in data),
        }
        for name, data in sorted(rows.items())
    ]


class Block(NamedTuple):
    high: float
    low: float
    worst: float
    total: float
    rows: list

    def score(self):
        return (self.worst, self.total, self.high, self.low)


def blocks(doses, h, l, limit, fold):
    if not 0 < 2 * l <= h <= limit:
        return []
    options = [[k for k in doses if k <= limit and ratio(k, u) <= fold] for u in (h, l)]
    good = []
    for x, y in product(*options):
        if 2 * y > x:
            continue
        a, b = ratio(x, h), ratio(y, l)
        shared = align(doses[x], doses[y])
        if len(shared) >= 3:
            good.append(Block(x, y, max(a, b), a + b, shared))
    return sorted(good, key=Block.score)


def assess_pair(blocks):
    if not blocks:
        return {"paired": False, "possible": 0}
    top = blocks[0]
    out = {
        "paired": True,
        "possible": len(blocks),
        "worst_ratio": top.worst,
        "at_high": top.high,
        "at_low": top.low,
        "common_lines": len(top.rows),
        "common_assays": sum(r["assays"] for r in top.rows),
    }
    for side in ("high", "low"):
        signals = [r[side] for r in top.rows]
        out[side + "_activity"] = median(signals)
        out[side + "_line_warnings"] = sum(x < -20 for x in signals)
        out[side + "_min"] = min(signals)
        out[side + "_max"] = max(signals)
    out["warning"] = min(out["high_activity"], out["low_activity"]) < -20
    return out


def nearby(series, h, l):
    close = [t for x, t in series.items() if min(ratio(h, x), ratio(l, x)) <= 2]
    return {
        "nearby": len(close),
        "warnings": sum(t.flag20 for t in close),
        "any_low_line": sum(t.low20 > 0 for t in close),
    }


def panel():
    t = read("panel.csv.gz")
    return group(t[(t.version == "all") & t.eligible])


def cases():
    pairs = queries(roster())
    pairs["bound"] = pairs.free_peak_min_uM.where(
        pairs.kind != "alternate", pairs.free_peak_max_uM
    )
    # Hypothetical binding windows are explicitly outside the usual exposure test.
    binding = read("../media_limits/review.csv")
    keys = ["key", "name", "start_inclusive_uM", "low_uM"]
    b = (
        binding[keys]
        .drop_duplicates()
        .rename(columns={"start_inclusive_uM": "high_uM"})
    )
    b["bound"] = b.high_uM
    b["kind"] = "binding only"
    b["prior_outcome"] = "hypothetical"
    if not b.high_uM.ge(2 * b.low_uM).all():
        raise ValueError("binding values")
    return pd.concat([pairs, b], ignore_index=True)


def comparisons(t, grids, ref):
    rows = []
    lines = []
    for r in t.itertuples():
        condition = dict(
            key=r.key,
            name=r.name,
            kind=r.kind,
            prior=r.prior_outcome,
            growth=r.growth_data,
            reused=r.reused,
            high_uM=r.high_uM,
            low_uM=r.low_uM,
            bound=r.bound,
            **nearby(ref.get(r.key, {}), r.high_uM, r.low_uM),
        )
        for limit, top in [("unrestricted", float("inf")), ("original", r.bound)]:
            if limit == "original" and r.kind == "binding only":
                continue
            for version, g in grids.items():
                for fold in [1.1, 1.25, 2.0]:
                    choices = blocks(g.get(r.key, {}), r.high_uM, r.low_uM, top, fold)
                    meta = dict(
                        **condition, version=version, levels=limit, tolerance=fold
                    )
                    rows.append(dict(**meta, **assess_pair(choices)))
                    if choices and fold == 1.25:
                        lines.extend(
                            dict(
                                **meta,
                                at_high=choices[0].high,
                                at_low=choices[0].low,
                                **row,
                            )
                            for row in choices[0].rows
                        )
    return pd.DataFrame(rows), pd.DataFrame(lines)


def run(check):
    check_lock()
    ref = panel()
    grids = dict(groups())
    pairs, lines = comparisons(cases(), grids, ref)
    emit("same_tests.csv.gz", pairs, check)
    emit("same_cells.csv.gz", lines, check)
    report = pairs.query("version=='all' & tolerance==1.25 & levels=='original'")
    print(
        report.groupby("kind").agg(
            n=("key", "size"),
            both=("paired", "sum"),
            warning=("warning", "sum"),
            near=("warnings", "sum"),
        )
    )
    print(report[report.paired & report.reused.eq(True)].name.to_list())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    run(not ap.parse_args().write)
