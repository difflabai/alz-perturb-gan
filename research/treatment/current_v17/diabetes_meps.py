"""Compare two diabetes drug classes in MEPS. Export aggregate results only."""

import argparse
import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import diabetes_rank as rank
    from diabetes_rank import HERE, D, P, publish, read, stamp
require_local(rank, rank.i)
SURVEY = rank.DRUGS
PRIMARY = rank.i.PRIMARY
AGE = {"copd": 40, "osteo": 65, "alz": 60}[D]
DISEASE = {
    "copd": ("urgent", "all_hospitals", "stairs"),
    "osteo": ("limb", "women", "women_bone", "stairs"),
    "alz": ("assistance", "severe"),
}[D]
CHECKS = ("again", "sustained", "new_report", "single", *DISEASE)
OUT = ("coverage", "survey", "checks", "omitted", "weights")
RECEIPT = P / "survey.json"


@contextmanager
def survey_imports():
    # Several projects share module names. Keep survey readers separate from training.
    modules = [
        "cohorts",
        "compare",
        "baseline",
        "followup",
        "effects",
        "files",
        "survey",
        "exams",
        "select_users",
        "sensitivity",
    ]
    original = {k: sys.modules.pop(k) for k in modules if k in sys.modules}
    with local_imports():
        sys.path.insert(0, str(HERE.parent / "follow_up_groups"))
        try:
            yield
        finally:
            for k in modules:
                sys.modules.pop(k, None)
            sys.modules.update(original)


with survey_imports():
    import baseline as base
    import cohorts
    import effects as fx
    import followup as fu
    import sensitivity as sx
if (
    fx.STUDY != D
    or base.KEY != ["PANEL", "DUPERSID"]
    or fx.HERE != HERE.parent / "follow_up_groups"
    or base.files.SET["age"] != AGE
):
    raise ValueError("Wrong study")
for module, folder in [
    (fx, "follow_up_groups"),
    (base, "follow_up_groups"),
    (sx, "follow_up_groups"),
    (fu, "follow_up_groups"),
    (base.files, "daily_function"),
    (fx.previous, "daily_function"),
    (cohorts, "daily_function"),
    (fx.exams, "survey_exams"),
]:
    if Path(module.__file__).resolve().parent != HERE.parent / folder:
        raise ValueError("Mismatched survey reader")


KEY = base.KEY
SPLIT = r"\s*(?:-|;|/| and )\s*"
COMPANION = {
    "metformin": ("metformin",),
    "insulin": ("insulin",),
    "incretin": (
        "liraglutide",
        "semaglutide",
        "dulaglutide",
        "exenatide",
        "tirzepatide",
        "albiglutide",
        "lixisenatide",
    ),
    "other_diabetes": (
        "acarbose",
        "miglitol",
        "repaglinide",
        "nateglinide",
        "pramlintide",
    ),
}


def separate(name):
    parts = re.split(SPLIT, name)
    if not all(parts):
        return ()
    return tuple(parts)


def identify(name):
    targets = [k for k in separate(name) if k.endswith(("gliptin", "gliflozin"))]
    if not targets:
        if re.search("gliptin|gliflozin", name):
            raise ValueError("Unrecognized target formulation")
        return ""
    if len(targets) > 1 or targets[0] not in SURVEY:
        return "other"
    return targets[0]


def purchases(rx, round_id):
    products = rx[rx.PURCHRD.eq(round_id)].copy()
    if products.drug.isna().any():
        raise ValueError("Unnamed product")
    codes = {s: identify(s) for s in products.drug.unique()}
    products["target"] = products.drug.map(codes)
    return products.reset_index(drop=True)


def targets(first):
    all_active = first[first.target.ne("")].copy()
    all_active["reported"] = all_active.RXBEGYRX.where(
        all_active.RXBEGYRX.between(1900, 2023)
    )
    all_active["linked"] = all_active.PCIMPFLG.eq(1)
    all_active["combo"] = all_active.target != all_active.drug
    v = all_active.groupby(KEY, as_index=False).agg(
        drug=("target", "first"),
        types=("target", "nunique"),
        orders=("target", "size"),
        matched=("linked", "max"),
        uses_combo=("combo", "max"),
        start=("reported", "min"),
    )
    return v[v.drug.isin(SURVEY) & v.types.eq(1)].drop(columns="types")


def covariates(first):
    parts = first.drug.str.split(SPLIT, regex=True).explode()
    sets = {}
    for row in base.GROUPS.itertuples():
        known = (row.reference + " " + row.others + " " + row.extra_exclusions).split()
        terms = {s.replace("_", " ") for s in known}
        if terms & set(SURVEY):
            raise ValueError("Target among adjustment factors")
        sets[row.group] = parts.isin(terms)
    for key, terms in COMPANION.items():
        if key in sets:
            raise ValueError("Duplicate adjustment")
        sets[key] = (
            parts.str.contains(r"\binsulin\b", regex=True)
            if key == "insulin"
            else parts.isin(terms)
        )
    v = (
        first.groupby(KEY, as_index=False)
        .drug.nunique()
        .rename(columns={"drug": "med_count"})
    )
    for name, uses in sets.items():
        ids = parts[uses].index.unique()
        field = "uses_" + name
        w = first.loc[ids, KEY].drop_duplicates().assign(**{field: 1.0})
        v = v.merge(w, on=KEY, how="left", validate="1:1")
        v[field] = v[field].fillna(0.0)
    return v


def roster(people, rx):
    v = people.loc[people.diabetes.eq(1) & people.year.ge(2013)].copy()
    q = rx.merge(v[KEY], on=KEY, validate="m:1")
    first = purchases(q, 1)
    second = purchases(q, 2)
    v = v.merge(targets(first), on=KEY, validate="1:1")
    v = v.merge(covariates(first), on=KEY, validate="1:1")
    again = (
        second[second.target.isin(SURVEY)][KEY + ["target"]]
        .drop_duplicates()
        .rename(columns={"target": "drug"})
        .assign(purchase=1)
    )
    v = v.merge(again, on=KEY + ["drug"], how="left", validate="1:1")
    v["repeat2"] = v.purchase.eq(1)
    v["start"] = v.start.where(v.start.le(v.year))
    v["prior"] = v.start.lt(v.year)
    v["new_report"] = v.start.eq(v.year)
    v["sustained"] = v.prior | v.orders.ge(2)
    if (
        v.duplicated(KEY).any()
        or not v.age.ge(AGE).all()
        or not v.drug.isin(SURVEY).all()
    ):
        raise ValueError("Invalid roster")
    return v


def check_coverage():
    rows = list(base.files.MAPPING.values())
    if not rows or len({r["module"] for r in rows}) != len(rows):
        raise ValueError("Check source identifiers")
    # Check every used program year, including the second year of conditions.
    for year in range(2008, 2024):
        for kind in ["panel", "purchases", *(["generic"] if year < 2013 else [])]:
            if (kind, year) not in base.files.MAPPING:
                raise ValueError("Survey panel missing")
        if D in ("copd", "osteo"):
            for yr in (year, year + 1):
                if ("condition", yr) not in base.files.MAPPING:
                    raise ValueError("Follow-up missing")
    return len(rows)


def covered(v):
    rows = []
    risk, y = fx.endpoint(v, "main")
    for drug in SURVEY:
        g = v.loc[v.drug.eq(drug) & risk & y.notna()]
        safe = fx.safe
        row = {
            "drug": drug,
            "eligible": safe((v.drug.eq(drug) & risk).sum()),
            "assessed": safe(len(g)),
            "sustained": safe(g.sustained.sum()),
        }
        if D == "copd":
            row.update(
                smoking_report=safe(g.ADSMOK2.isin([1, 2]).sum()),
                smokes_now=safe(g.ADSMOK2.eq(1).sum()),
                emphysema=safe(g.EMPHDXY1.eq(1).sum()),
            )
        if D == "osteo":
            row["osteoporosis_record"] = safe(g.bone.eq(1).sum())
        rows.append(row)
    return rows


def pair(v, spec):
    if spec == rank.CLASS:
        u = v.assign(first=v.drug.isin(rank.i.SGLT).astype(int))
    elif spec == PRIMARY:
        g = v[v.drug.isin(spec)]
        u = g.assign(first=g.drug.eq(spec[0]).astype(int))
    else:
        raise ValueError("Unexpected contrast")
    return u


def shared(v, mode):
    if mode == "new_report":
        v = v[v.new_report]
    if mode == "single":
        v = v[~v.uses_combo]
    risk, _ = fx.endpoint(v, mode)
    years = v[risk].groupby("year")["first"].nunique()
    return v[v.year.isin(years.index[years.eq(2)])].copy()


def weight_detail(v, info, estimate):
    risk, y = fx.endpoint(v, "main")
    g = v.loc[risk & y.notna()].copy()
    g["event"] = 100 * y.loc[g.index].astype(float)
    if not sx.supported(g):
        raise ValueError("Unsupported group")
    methods = []
    for method in ("no weighting", "survey", "equal start", "full"):
        r = sx.report(g, "main", method)
        if method == "full":
            np.testing.assert_allclose(
                r["difference"], estimate["difference"], atol=1e-10, rtol=0
            )
        if method == "survey":
            np.testing.assert_allclose(
                r["difference"], estimate["unadjusted"], atol=1e-10, rtol=0
            )
        if method == "equal start" and (
            min(r["first_effective"], r["second_effective"]) < 25 or r["balance"] > 0.15
        ):
            r = {"method": method, "decision": "poor overlap or balance"}
        else:
            r["decision"] = "comparable"
        methods.append({**info, **r})
    return methods


def leave_out(v, clusters, info, full, years):
    # Export only ranges. No counts or year-level estimates by omission.
    values = []
    for year in years:
        record = fx.estimate(v[v.year != year], clusters, "omit", info)
        if record["decision"] == "comparable":
            values.append(record["difference"])
    return dict(
        **info,
        panels=len(years),
        supported=len(values),
        low=min(values, default=""),
        high=max(values, default=""),
        flipped=sum(float(x) * full <= 0 for x in values),
        stable=len(values) == len(years) and all(float(x) * full > 0 for x in values),
    )


def compute(v, clusters):
    main, detail, weight, stability = [], [], [], []
    for spec in (rank.CLASS, PRIMARY):
        all_users = pair(v, spec)
        info = {
            "kind": "group" if spec == rank.CLASS else "pair",
            "first": spec[0],
            "second": spec[1],
        }
        g = shared(all_users, "main")
        years = sorted(g.year.unique())
        root = fx.estimate(g, clusters, "main", info)
        root.update(panels=len(years))
        main.append(root)
        for mode in CHECKS:
            sub = shared(all_users, mode)
            rec = fx.estimate(sub, clusters, mode, info)
            rec["panels"] = sub.year.nunique()
            detail.append(rec)
        if root["decision"] == "comparable":
            weight.extend(weight_detail(g, info, root))
            stability.append(leave_out(g, clusters, info, root["difference"], years))
    return {
        k: (
            pd.DataFrame(rows)
            if rows
            else pd.DataFrame(columns=["first", "second", "kind"])
        )
        for k, rows in zip(
            OUT, (covered(v), main, detail, stability, weight), strict=True
        )
    }


def manifest():
    root = HERE.parent
    files = [
        rank.LOCK,
        HERE / "diabetes_meps.py",
        *(P / (k + ".csv") for k in OUT),
    ]
    files.extend(
        Path(m.__file__).resolve()
        for m in (base, base.files, sx, cohorts, fx, fx.previous, fx.exams, fu)
    )
    files.extend(
        [
            base.files.EXAM / "groups.csv",
            base.files.HERE / "design.json",
            base.files.HERE / "sources.csv",
        ]
    )
    if D == "copd":
        files.append(fx.HERE / "condition_sources.csv")
    return {
        "disease": D,
        "source_count": check_coverage(),
        "files": {str(p.relative_to(root)): stamp(p) for p in files},
    }


def frozen():
    rank.frozen()
    if json.loads(RECEIPT.read_bytes()) != manifest():
        raise ValueError("Survey comparison changed")
    return {key: read(P / (key + ".csv")) for key in OUT}


def run(cache, check):
    rank.frozen()
    check_coverage()
    fx.verify(cache)
    people, rx, clusters = fx.inputs(cache, True)
    v = roster(fx.supplement(cache, people), rx)
    if set(people.year) != set(base.files.YEARS):
        raise ValueError("Missing survey years")
    out = compute(v, clusters)
    for k, g in out.items():
        if set(base.KEY + ["age", "year", "SDMVPSU", "SDMVSTRA"]) & set(g):
            raise ValueError("Aggregate output only")
        publish(P / (k + ".csv"), g, check)
    publish(RECEIPT, manifest(), check)
    frozen()
    print(D, out["survey"].decision.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--check", action="store_true")
    opts = cli.parse_args()
    run(opts.cache, opts.check)
