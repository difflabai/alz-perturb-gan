"""Freeze the choices and exposure checks independently of trial and survey outcomes."""

import argparse
import json

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import memory_infer as inf
    from memory_infer import HERE, P, panel, publish, read
    from memory_panel import ACTIVE, PEAK, stamp
with local_imports():
    import second_gene_rank as second
require_local(inf, panel, second, second.daily)
LOCK = P / "lock.json"
ROUND = HERE.parents[1] / "rounds" / "2026-12-21-pressure-memory"
FILES = ["scores.csv", "choices.csv", "sensitivity.csv"]
MAIN = second.MAIN
PRIOR = "Pilot preference"
CAN = "candesartan"
LIS = "lisinopril"
PRE = "candesartan cilexetil"
LOS = "losartan"
TEL = "telmisartan"
PAIRS = [
    (CAN, LIS),
    (PRE, LIS),
    (LOS, LIS),
    (ACTIVE, LIS),
    (TEL, "ramiprilat"),
    (TEL, "ramipril"),
]
METHODS = [k + "_" + m for k in second.RULES for m in second.TISSUE]


def label(k):
    rule, tissue = k.split("_")
    return second.TISSUE[tissue] + " · " + second.RULES[rule]


def options(a, b):
    yield "standard", 1000, 1000, "named"
    if {a, b} <= set(PEAK):
        yield "standard", 1000, 1000, "neutral"
        for tag, x, y in [("matched", 5, 5), ("plasma", PEAK[a], PEAK[b])]:
            for n in ["named", "neutral"]:
                yield tag, x, y, n


def contrast(x, y, first, second):
    delta = x - y
    if not np.isfinite(delta):
        raise ValueError("Invalid score")
    return delta, first if delta > 0 else second if delta < 0 else min(first, second)


def order(v):
    ix = v.set_index(["molecule", "nm", "label"], verify_integrity=True)
    rows = []
    for a, b in PAIRS:
        for setting, x, y, n in options(a, b):
            s = ix.loc[(a, x, n)]
            t = ix.loc[(b, y, n)]
            for k in METHODS:
                u, w = s[k], t[k]
                gap, win = contrast(u, w, a, b)
                rows.append(
                    {
                        "first": a,
                        "second": b,
                        "setting": setting,
                        "naming": n,
                        "first_nm": x,
                        "second_nm": y,
                        "method": k,
                        "rule": label(k),
                        "a": u,
                        "b": w,
                        "gap": gap,
                        "tie": gap == 0,
                        "choice": win,
                        "id": s.id if win == a else t.id,
                    }
                )
    out = pd.DataFrame(rows)
    if (
        len(out) != 21 * len(METHODS)
        or out.duplicated(["first", "second", "setting", "naming", "method"]).any()
    ):
        raise ValueError("Unexpected comparisons")
    return out


def checks(v):
    x = v[v["first"].isin([CAN, LOS, ACTIVE])]
    index = ["first", "second", "setting", "first_nm", "second_nm", "method", "rule"]
    named = x[x.naming == "named"].set_index(index, verify_integrity=True)
    neutral = (
        x[x.naming == "neutral"]
        .set_index(index, verify_integrity=True)
        .loc[named.index]
    )
    changes = named[["a", "b"]].sub(neutral[["a", "b"]]).abs().max(axis=1)
    changed = named.choice != neutral.choice
    over = changes > named.gap.abs()
    return pd.DataFrame(
        {
            "named": named.gap,
            "neutral": neutral.gap,
            "largest_shift": changes,
            "switched": changed,
            "shift_exceeds": over,
            "sensitive": over | changed,
        }
    ).reset_index()


def selected(c):
    t = c[
        (c["first"] == CAN)
        & (c.second == LIS)
        & (c.setting == "standard")
        & (c.naming == "named")
    ]
    if len(t) != len(METHODS) or not t.method.is_unique or not t.rule.is_unique:
        raise ValueError("Ambiguous order")
    return t


def picks(c):
    t = selected(c)
    ids = {v: k for k, v in panel.IDS.items()}
    ans = {PRIOR: [ids[CAN]]}
    for s in t.itertuples():
        if s.id != ids[s.choice]:
            raise ValueError("Wrong treatment")
        ans[s.rule] = [s.id]
    return ans


def receipt():
    paths = [
        inf.RECEIPT,
        HERE / "second_gene_rank.py",
        HERE / "memory_rank.py",
        HERE / "everyday_rank.py",
        *[P / f for f in FILES],
        ROUND / "picks.json",
        ROUND / "round.json",
    ]
    return {str(f.relative_to(HERE.parents[1])): stamp(f) for f in paths}


def frozen():
    inf.frozen()
    if json.loads(LOCK.read_text()) != receipt():
        raise ValueError("Changed choices")
    tables = [read(P / f) for f in FILES]
    x = order(tables[0])
    publish(P / FILES[1], x, True)
    publish(ROUND / "picks.json", picks(x), True)
    return tables


def run(check):
    panel_rows, keys, tissue, values = inf.frozen()
    s = second.scores(keys, tissue, values).rename(columns={"parent": "key"})
    v = panel_rows.merge(s, on="key", how="inner", validate="1:1")
    if len(v) != len(s) or len(v) != len(panel_rows):
        raise ValueError("Missing scores")
    c = order(v)
    for name, t in zip(FILES, [v, c, checks(c)], strict=True):
        publish(P / name, t, check)
    meta = {
        "title": "Which drug would we check for better memory retention?",
        "endpoint": "A clear difference in final 12-month memory retention in CALIBREX that survives the missing-outcome check.",
        "design": "Retrospective. One slot from two existing blood pressure medicines. Study results were already public. This measures retention on a word test, not Alzheimer’s prevention.",
        "source": "research/treatment/current_v17/MEMORY_PRESSURE_PLAN.md",
    }
    publish(ROUND / "round.json", meta, check)
    publish(ROUND / "picks.json", picks(c), check)
    publish(LOCK, receipt(), check)
    frozen()
    print(
        c.loc[
            c.method == MAIN, ["first", "second", "setting", "naming", "gap", "choice"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
