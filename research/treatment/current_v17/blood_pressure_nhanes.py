"""Compare the same records in a separate set of cross-sectional health exams."""

import argparse
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import blood_pressure_eval as e
require_local(e)
P, D, HERE, r, h = e.P, e.D, e.HERE, e.r, e.h
ex = h.fx.exams
ROOT = HERE.parent / "survey_exams"
with h.survey_imports():
    sys.path.insert(0, str(ROOT))
    select = importlib.import_module("select_users")
if select.HERE != ROOT or select.SET != ex.SET or select.STUDY != D or ex.STUDY != D:
    raise ValueError("Exam project mismatch")
MODES = ("all", "year", "earlier", "later")
FILES = ("exam_coverage", "exams", "exam_checks", "exam_agreement")
LOCK = P / "exams.json"


def roster(people, rx):
    if rx.index.has_duplicates:
        raise ValueError("Exposure row labels must be unique")
    q = rx.copy()
    q["drug"] = q.drug.str.replace(r"\s*(?:/| and |-)\s*", ";", regex=True)
    (g,) = [v for k, v in select.grouped(people, q, h.groups()) if k.group == "bp"]
    g = g.drop(columns=["uses_bp"])
    if (
        g.duplicated(select.KEYS).any()
        or not set(g.drug) <= set(h.SURVEY)
        or not g.BPQ020.eq(1).all()
    ):
        raise ValueError("Unexpected exposure")
    if {"uses_bp", "uses_ace", "uses_arb", "uses_calcium"} & set(g):
        raise ValueError("Treatment identifies the group")
    return g


def coverage(v):
    for drug in h.SURVEY:
        g = v[v.drug.eq(drug)]
        t = g[g.complete]
        row = {
            "drug": drug,
            "eligible": ex.safe(len(g)),
            "complete": ex.safe(len(t)),
            "missing": ex.safe(len(g) - len(t)),
            "closer": ex.safe(t.closer.sum()),
        }
        if D == "copd":
            row.update(
                current=ex.safe(t.SMQ040.isin([1, 2]).sum()),
                former=ex.safe(t.SMQ040.eq(3).sum()),
            )
        yield row


def examine(g, clusters, first, second):
    if (first, second) not in h.PAIRS:
        raise ValueError("Pair order")
    a = g[g.drug.isin([first, second])].copy()
    a["first"] = a.drug.eq(first).astype(int)
    row = {"first": first, "second": second, "primary": (first, second) == h.PRIMARY}
    if min(a["first"].sum(), len(a) - a["first"].sum()) < 50:
        return dict(**row, decision="few users"), []
    checks = [{**row, **ex.check(a, clusters, mode, [])} for mode in MODES]
    main = checks[0].copy()
    if main["decision"] == "comparable":
        main.update(ex.missing_exam(a))
        other = [q.get("difference") for q in checks[1:]] + [
            main[k] for k in ("second_measure", "missing_low", "missing_high")
        ]
        main.update(
            stable=all(x is not None and x * main["difference"] > 0 for x in other),
            failed=sum(x is None for x in other),
            opposite=sum(x is not None and x * main["difference"] <= 0 for x in other),
        )
    return main, checks


def direction(main):
    if [(q["first"], q["second"]) for q in main] != list(h.PAIRS):
        raise ValueError("Missing exam")
    corrected = ex.holm([q.get("p", 1.0) for q in main])
    for q, p in zip(main, corrected, strict=True):
        ok = q["decision"] == "comparable"
        pick = r.winner(q["first"], q["second"], q["difference"]) if ok else "unknown"
        flag = ok and p < 0.05 and q["low"] * q["high"] > 0 and q["stable"]
        yield dict(
            **q, holm=p if ok else "", point=pick, supported=pick if flag else "unknown"
        )


def compare(main, survey, picks):
    for g in (main, survey):
        if list(g[e.KEY].itertuples(index=False, name=None)) != list(h.PAIRS):
            raise ValueError("Wrong comparisons")
    target = picks[
        (picks.level == 1000)
        & (picks.tag == "named")
        & (picks.method == "balanced")
        & picks.survey
    ]
    if set(target.profile) != set(r.PROFILES) or len(target) != 3 * 15:
        raise ValueError("Missing choice")
    rules = target.pivot(index=e.KEY, columns="profile", values="pick")
    if rules.isna().any().any():
        raise ValueError("No call")
    for x, y in zip(main.itertuples(), survey.itertuples(), strict=True):
        pair = x.first, x.second
        row = {
            "first": x.first,
            "second": x.second,
            "primary": pair == h.PRIMARY,
            "exam": x.point,
            "exam_flag": x.supported,
            "follow_up": y.point,
            "follow_up_flag": y.supported,
            "between": e.compare(pair, x.point, y.point),
        }
        for name in r.PROFILES:
            call = rules.at[pair, name]
            row[name] = call
            row[name + "_vs_exam"] = e.compare(pair, call, x.point)
            row[name + "_vs_follow_up"] = e.compare(pair, call, y.point)
        yield row


def compute(v, clusters, survey, picks):
    rows = []
    checks = []
    for pair in h.PAIRS:
        main, detail = examine(v, clusters, *pair)
        rows.append(main)
        checks.extend(detail)
    measured = pd.DataFrame(direction(rows))
    return {
        "exam_coverage": pd.DataFrame(coverage(v)),
        "exams": measured,
        "exam_checks": pd.DataFrame(
            checks, columns=None if checks else [*e.KEY, "check", "decision"]
        ),
        "exam_agreement": pd.DataFrame(compare(measured, survey, picks)),
    }


def manifest():
    files = [
        h.RECEIPT,
        r.LOCK,
        HERE / "BLOOD_PRESSURE_CHECKS.md",
        HERE / "blood_pressure_nhanes.py",
        HERE / "blood_pressure_eval.py",
        *(
            ROOT / name
            for name in (
                "select_users.py",
                "exams.py",
                "design.json",
                "sources.csv",
                "groups.csv",
            )
        ),
        *(P / (k + ".csv") for k in FILES),
    ]
    return {
        "project": D,
        "files": {str(k.relative_to(HERE.parent)): h.stamp(k) for k in files},
    }


def frozen():
    h.frozen()
    if json.loads(LOCK.read_text()) != manifest():
        raise ValueError("Changed exam")
    return {k: h.read(P / (k + ".csv")) for k in FILES}


def sources(cache):
    if cache.resolve().is_relative_to(HERE.parents[2]):
        raise ValueError("Use an external cache")
    select.sources(SimpleNamespace(cache=cache, download=False, write=False))


def run(cache, check):
    survey = h.frozen()["results"]
    picks = r.frozen()["calls"]
    sources(cache)
    people, rx, clusters = select.cohorts(cache)
    v = roster(people, rx)
    x = select.read_module(cache, select.SET["exam"])
    g = ex.attach(v, x)
    tables = compute(g, clusters, survey, picks)
    for k in FILES:
        if set(select.KEYS + ex.CLUSTER + ["age", "RXDDAYS"]) & set(tables[k]):
            raise ValueError("Aggregates only")
        h.publish(P / (k + ".csv"), tables[k], check)
    h.publish(LOCK, manifest(), check)
    frozen()
    print(D, tables["exams"].decision.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
