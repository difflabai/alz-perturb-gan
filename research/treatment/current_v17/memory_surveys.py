"""Compare classes and exact molecules separately using the two published survey designs."""

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import memory_rank as rank
    from memory_rank import HERE, LIS, LOS, P, publish, stamp
require_local(rank)
BASE = HERE.parent
ARB = [
    "valsartan",
    "losartan",
    "irbesartan",
    "telmisartan",
    "candesartan",
    "eprosartan",
    "olmesartan",
    "azilsartan",
]
ACE = [
    "lisinopril",
    "benazepril",
    "enalapril",
    "quinapril",
    "ramipril",
    "captopril",
    "fosinopril",
    "moexipril",
    "perindopril",
    "trandolapril",
]
NAMES = ARB + ACE
PAIRS = ["named", "classes", "other members"]
MEPS = "MEPS"
NHANES = "NHANES"
MODES = {
    MEPS: ["main", "early", "late", "sustained", "assistance", "severe"],
    NHANES: ["all", "year", "earlier", "later"],
}
FILES = {MEPS: "limitations.csv", NHANES: "recall.csv"}
TESTS = P / "surveys.csv"
REPORT = P / "surveys.json"


@contextmanager
def study_imports():
    # The ALZ modeling and MEPS projects each have their own cohorts.py.
    modules = [
        "cohorts",
        "files",
        "baseline",
        "effects",
        "followup",
        "compare",
        "select_users",
        "exams",
    ]
    previous = {k: sys.modules.pop(k) for k in modules if k in sys.modules}
    with local_imports():
        try:
            sys.path.insert(0, str(BASE / "follow_up_groups"))
            yield
        finally:
            for k in modules:
                sys.modules.pop(k, None)
            sys.modules.update(previous)


with study_imports():
    import effects as fx
    import select_users as sel
    from baseline import GROUPS, rosters

exams = fx.exams
if (
    fx.STUDY != "alz"
    or fx.HERE != BASE / "follow_up_groups"
    or Path(fx.previous.__file__).resolve() != BASE / "daily_function" / "compare.py"
    or sel.HERE != BASE / "survey_exams"
    or exams.STUDY != "alz"
):
    raise ValueError("Wrong cohort code")


def groups():
    g = GROUPS[~GROUPS.group.isin(["ace", "arb"])].copy().reset_index(drop=True)
    for r in g.itertuples():
        if set((r.reference + " " + r.others + " " + r.extra_exclusions).split()) & set(
            NAMES + ["aliskiren"]
        ):
            raise ValueError("Study indicator in adjustment")
    g.loc[len(g)] = ["bp", ARB[0], " ".join(NAMES[1:]), "aliskiren", "pressure"]
    return g


def subsets(v):
    if not v.drug.isin(NAMES).all():
        raise ValueError("Unexpected treatment")
    v = v.drop(columns="uses_bp").copy()
    if {"uses_ace", "uses_arb"} & set(v.columns):
        raise ValueError("Exposure in adjustment")
    v["first"] = v.drug.isin(ARB).astype(int)
    index = v.drug.isin([LOS, LIS])
    return dict(zip(PAIRS, [v[index], v, v[~index]], strict=True))


def meps(cache):
    fx.verify(cache)
    people, rx, clusters = fx.inputs(cache, True)
    people = fx.supplement(cache, people)
    (v,) = [x for r, x in rosters(people, rx, groups()) if r.group == "bp"]
    v = v[v.COGLIM1.eq(2)]
    if (
        v.duplicated(fx.KEY).any()
        or not v.HIBPDXY1.eq(1).all()
        or not v.age.ge(60).all()
    ):
        raise ValueError("Eligibility")
    rows = []
    for name, x in subsets(v).items():
        for mode in MODES[MEPS]:
            rows.append(fx.estimate(x, clusters, mode, {"pair": name, "kind": MEPS}))
    return pd.DataFrame(rows)


def recall(cache):
    sel.sources(SimpleNamespace(cache=cache, download=False, write=False))
    p, rx, clusters = sel.cohorts(cache)
    (v,) = [x for r, x in sel.grouped(p, rx, groups()) if r.group == "bp"]
    if (
        v.duplicated(sel.KEYS).any()
        or not v.BPQ020.eq(1).all()
        or not v.age.ge(60).all()
    ):
        raise ValueError("Eligibility")
    pieces = subsets(v)
    exam = sel.read_module(cache, "CFQ")
    rows = []
    for name, x in pieces.items():
        n, m = [x["first"].eq(i).sum() for i in [1, 0]]
        frame = exams.attach(x, exam)
        for mode in MODES[NHANES]:
            item = {
                "kind": NHANES,
                "pair": name,
                "first_start": sel.safe(n),
                "second_start": sel.safe(m),
            }
            if min(n, m) < 50:
                rows.append(dict(**item, check=mode, decision="few users"))
                continue
            stats = exams.check(frame, clusters, mode, [])
            if mode == "all" and stats["decision"] == "comparable":
                stats.update(exams.missing_exam(frame))
            rows.append({**item, **stats})
    return pd.DataFrame(rows)


def summarize(tables):
    rows = []
    for k, modes in MODES.items():
        table = tables[k]
        if (
            set(zip(table.pair, table.check, strict=True))
            != {(a, b) for a in PAIRS for b in modes}
            or table.duplicated(["pair", "check"]).any()
            or set(table.kind) != {k}
        ):
            raise ValueError("Comparison grid changed")
        z = table[table.check.eq(modes[0])].set_index("pair")
        for name in PAIRS[:2]:
            r = z.loc[name]
            row = {
                "kind": k,
                "pair": name,
                "decision": r.decision,
                "first_n": r.get("first_n"),
                "second_n": r.get("second_n"),
                "units": "words" if k == NHANES else "per 100",
            }
            if r.decision == "comparable":
                if (
                    not np.isfinite(
                        [r.p, r.difference, r.low, r.high, r.unadjusted]
                    ).all()
                    or not 0 <= r.p <= 1
                    or not r.low < r.difference < r.high
                ):
                    raise ValueError("Invalid estimate")
                row.update(
                    raw=r.unadjusted,
                    low=r.low,
                    difference=r.difference,
                    high=r.high,
                    p=r.p,
                    supports_arb=bool(
                        r.difference > 0 if k == NHANES else r.difference < 0
                    ),
                )
            rows.append(row)
    out = pd.DataFrame(rows)
    out["holm"] = exams.holm([r.get("p", 1.0) for r in rows])
    return out


def receipt():
    paths = [
        rank.LOCK,
        HERE / "memory_surveys.py",
        TESTS,
        *[P / f for f in FILES.values()],
    ]
    for folder, files in {
        "survey_exams": "select_users.py design.json groups.csv exams.py sources.csv",
        "daily_function": "files.py design.json cohorts.py compare.py sources.csv",
        "follow_up_groups": "baseline.py effects.py followup.py",
    }.items():
        paths.extend(BASE / folder / f for f in files.split())
    return {str(f.relative_to(HERE.parents[1])): stamp(f) for f in paths}


def frozen():
    if json.loads(REPORT.read_text()) != receipt():
        raise ValueError("Changed survey evidence")
    return pd.read_csv(TESTS, float_precision="round_trip")


def run(households, exam, check):
    rank.frozen()
    tables = {MEPS: meps(households), NHANES: recall(exam)}
    for k, v in FILES.items():
        publish(P / v, tables[k], check)
    s = summarize(tables)
    publish(TESTS, s, check)
    publish(REPORT, receipt(), check)
    frozen()
    print(s.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("households", type=Path)
    p.add_argument("exam", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
