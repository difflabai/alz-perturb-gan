"""Count replicate fields with measurements and rescore the frozen medicine lists."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import recheck_ids as ids
from recheck_ids import FIRST, HERE, PANEL, ROOT, D, P, calls, save, stamp, table

YES, NO, OPEN = calls.YES, calls.NO, calls.OPEN


def revised(r):
    old = ids.discovery(r)
    if D == "alz":
        return old
    obs = [calls.e.number(v) for v in calls.replications(r) if v]
    _, cut = calls.REQUIRED[PANEL]
    result = calls.require(
        [
            calls.active(r),
            YES if len(obs) >= 2 else OPEN,
            *[YES if v >= cut else NO for v in obs],
        ]
    )
    if old != OPEN and result != old:
        raise ValueError("Changed established value")
    return result


def single(r):
    if D == "alz":
        raise ValueError("No duplicate condition on the tau curve")
    old = ids.discovery(r)
    values = [calls.e.number(v) for v in calls.replications(r) if v]
    return {
        "readings": len(values),
        "low": min(values) if values else np.nan,
        "high": max(values) if values else np.nan,
        "old": old,
        "revised": revised(r),
        "called": calls.active(r),
    }


def regrade(old, b):
    t = b.set_index("sid", verify_integrity=True)
    rows = []
    for r in old.itertuples():
        q = t.loc[[int(k) for k in r.sids.split("|")]]
        if set(q.cid) - set(r.cids.split("|")):
            raise ValueError("Changed compound")
        a, v, w = [calls.combine(q[k].tolist()) for k in ("old", "revised", "called")]
        if a != r.outcome or w != r.lab_calls or len(q) != r.submissions:
            raise ValueError("Historical call changed")
        rows.append(
            {
                "name": r.name,
                "key": r.key,
                "pool": r.pool,
                "ranked": r.ranked,
                "listed": r.listed,
                "prior_incomplete": r.incomplete,
                "sids": r.sids,
                "cids": r.cids,
                "readings": r.readings_per_row,
                "old": a,
                "revised": v,
                "called": w,
                "change": a != v,
                "low": q.low.min(),
                "high": q.high.max(),
                "level_uM": r.level_uM,
                "earlier_min_uM": r.earlier_min_uM,
                "earlier_max_uM": r.earlier_max_uM,
                "updated_min_uM": r.updated_min_uM,
                "updated_max_uM": r.updated_max_uM,
            }
        )
    return pd.DataFrame(rows)


def grade(t):
    picks = json.loads((ROOT / "picks.json").read_text())[PANEL]
    records = []
    for pool, methods in picks.items():
        e = t[t.pool.eq(pool)]
        for name, part in [
            ("all", e),
            ("listed", e[e.listed.eq(1)]),
            ("ranked", e[e.ranked.eq(1)]),
            ("previously incomplete", e[e.prior_incomplete.eq(1)]),
        ]:
            for k in ("old", "revised", "called"):
                records.append(summary(part, pool, k, name, "all"))
        w = e[e.ranked.eq(1)].set_index("key", verify_integrity=True)
        for rule, ks in methods.items():
            h = w.loc[ks]
            if len(set(ks)) != 10 or len(h) != 10:
                raise ValueError("Changed list")
            for k in ("old", "revised", "called"):
                records.append(summary(h, pool, k, "choices", rule))
    return pd.DataFrame(records)


def summary(x, pool, field, group, method):
    if not x[field].isin([YES, NO, OPEN]).all():
        raise ValueError("Invalid call")
    return {
        "pool": pool,
        "field": field,
        "group": group,
        "method": method,
        "n": len(x),
        "positive": int(x[field].eq(YES).sum()),
        "negative": int(x[field].eq(NO).sum()),
        "unknown": int(x[field].eq(OPEN).sum()),
        "added": int((x.old.eq(OPEN) & x[field].ne(OPEN)).sum()),
        "names": " | ".join(x.name[x[field].eq(YES)]),
    }


def run(folder, check):
    if D == "alz":
        raise ValueError("Use the tau curve definitions")
    reg = table(
        ROOT / "results.csv", dtype={"sids": str, "cids": str, "readings_per_row": str}
    )
    old = reg[reg.panel.eq(PANEL)]
    known = {int(sid) for z in old.sids for sid in z.split("|")}
    x = ids.frozen()
    index = set(x.sid)
    hold = set(ids.table(P / "samples.csv.gz").sid)
    cnt = Counter()
    rows = []
    for sid, cid, _, head, row in ids.read(folder, FIRST):
        v = single(dict(zip(head, row, strict=True)))
        cnt[(v["readings"], v["called"], v["old"], v["revised"], sid in index)] += 1
        if sid in hold or sid in known or v["revised"] == YES:
            rows.append(dict(sid=sid, cid=cid, match=sid in index, **v))
    a = pd.DataFrame(rows).sort_values("sid", ignore_index=True)
    report = pd.DataFrame(
        [(*k, num) for k, num in sorted(cnt.items())],
        columns=["readings", "called", "old", "revised", "match", "n"],
    )
    b = regrade(old, a)
    s = grade(b)
    if report.n.sum() != ids.COUNTS[FIRST] or not np.array_equal(a[a.match].sid, x.sid):
        raise ValueError("Denominator changed")
    for filename, data in [
        ("recorded.csv.gz", a),
        ("available.csv", report),
        ("previous.csv.gz", b),
        ("lists.csv", s),
    ]:
        save(P / filename, data, check)
    files = [
        P / "source.json",
        ROOT / "picks.json",
        ROOT / "results.csv",
        P / "recorded.csv.gz",
        P / "available.csv",
        P / "previous.csv.gz",
        P / "lists.csv",
        HERE / "RECHECK_READINGS.md",
        HERE / "recheck_first.py",
    ]
    save(P / "readings.json", {f.name: stamp(f) for f in files}, check)
    print(D, report.groupby("readings").n.sum().to_dict(), flush=True)
    print(
        s[s.group.eq("listed")][
            ["pool", "field", "n", "positive", "unknown", "added"]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
