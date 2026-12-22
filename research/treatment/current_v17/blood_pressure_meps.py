"""Compare preselected pairs on common baseline information using MEPS aggregates only."""

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import blood_pressure_rank as rank
    from blood_pressure_rank import HERE, PAIRS, D, P, panel, publish, read, stamp
require_local(rank)
SURVEY = panel.SURVEY
PRIMARY = tuple(sorted(rank.PRIMARY))
MODE = {
    "copd": ("urgent", "all_hospitals", "stairs", "current", "smoking_known"),
    "osteo": ("limb", "women", "women_bone", "stairs"),
    "alz": ("assistance", "severe"),
}[D]
ALL = ("main", "early", "late", "sustained", *MODE)
AGE = {"copd": 40, "osteo": 65, "alz": 60}[D]
OUT = ("coverage", "results", "checks", "omitted", "weights")
RECEIPT = P / "survey.json"
OTHER = [
    "chlorothiazide",
    "indapamide",
    "metolazone",
    "bendroflumethiazide",
    "polythiazide",
    "methyclothiazide",
    "trichlormethiazide",
    "quinethazone",
    "hydroflumethiazide",
    "benzthiazide",
    "cyclothiazide",
    "diltiazem",
    "verapamil",
    "bepridil",
    "clevidipine",
    "azelnidipine",
    "lercanidipine",
    "lacidipine",
    "manidipine",
    "candesartan_cilexetil",
    "olmesartan_medoxomil",
    "azilsartan_medoxomil",
]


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


def groups():
    g = base.GROUPS.copy()
    codes = ["ace", "arb", "calcium"]
    selected = g.group.isin(codes)
    if selected.sum() != 3 or g.group.eq("bp").any():
        raise ValueError("Expected the existing treatment groups")
    ingredients = set(OTHER)
    for col in ("reference", "others", "extra_exclusions"):
        ingredients.update(" ".join(g.loc[selected, col]).split())
    if not set(SURVEY) - {"chlorthalidone", "hydrochlorothiazide"} <= ingredients:
        raise ValueError("Incomplete class list")
    ingredients.update(SURVEY)
    g = g[~selected].reset_index(drop=True)
    # The available co-medication flags must not identify which arm a person takes.
    for k in ("reference", "others", "extra_exclusions"):
        if any(ingredients & set(r.split()) for r in g[k]):
            raise ValueError("Study drug in controls")
    g.loc[len(g)] = [
        "bp",
        SURVEY[0],
        " ".join(SURVEY[1:]),
        " ".join(sorted(ingredients - set(SURVEY))),
        "pressure",
    ]
    return g


def roster(people, rx):
    (v,) = [s for r, s in base.rosters(people, rx, groups()) if r.group == "bp"]
    v = v.drop(columns="uses_bp").copy()
    if (
        v.duplicated(base.KEY).any()
        or not v.drug.isin(SURVEY).all()
        or not v.HIBPDXY1.eq(1).all()
        or not v.age.ge(AGE).all()
    ):
        raise ValueError("Check age, hypertension and exposure")
    if {"uses_bp", "uses_ace", "uses_arb", "uses_calcium"} & set(v):
        raise ValueError("Exposure in adjustment factors")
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


def pair(v, first, second):
    if (first, second) not in PAIRS:
        raise ValueError("Unexpected contrast")
    g = v[v.drug.isin([first, second])].copy()
    return g.assign(first=g.drug.eq(first).astype(int))


def split(v, mode):
    if mode == "smoking_known":
        return v[v.ADSMOK2.isin([1, 2])]
    if mode == "current":
        return v[v.ADSMOK2.eq(1)]
    return v


def estimate(v, clusters, info, mode):
    if mode not in ALL:
        raise ValueError("Mode missing")
    return fx.estimate(split(v, mode), clusters, mode, info)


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


def observed(row):
    if row["decision"] != "comparable":
        return "unknown"
    return rank.winner(row["first"], row["second"], -row["difference"])


def assess(main, checks, weights, omit):
    if [(r["first"], r["second"]) for r in main] != list(PAIRS):
        raise ValueError("Incomplete correction")
    adjusted = fx.exams.holm(
        [q["p"] if q["decision"] == "comparable" else 1.0 for q in main]
    )
    for row, p in zip(main, adjusted, strict=True):
        key = (row["first"], row["second"])
        ok = row["decision"] == "comparable"
        first, second = (row[k] for k in ("first_start", "second_start"))
        row["users"] = (
            rank.winner(*key, int(first) - int(second))
            if "<10" not in (first, second)
            else "unknown"
        )
        row.update(
            primary=key == PRIMARY,
            point=observed(row),
            holm=p if ok else "",
            supported="unknown",
            stable=False,
        )
        if not ok:
            continue

        def this(items, key=key):
            return [q for q in items if (q["first"], q["second"]) == key]

        variants = this(checks)
        methods = this(weights)
        if (
            [q["check"] for q in variants] != list(ALL[1:])
            or len(methods) != 4
            or len(this(omit)) != 1
        ):
            raise ValueError("Incomplete checks")
        others = variants + methods
        missing = sum(q["decision"] != "comparable" for q in others)
        flip = sum(
            q["decision"] == "comparable" and q["difference"] * row["difference"] <= 0
            for q in others
        )
        row.update(
            unavailable=missing,
            reversed=flip,
            stable=bool(not missing and not flip and this(omit)[0]["stable"]),
        )
        if p < 0.05 and row["low"] * row["high"] > 0 and row["stable"]:
            row["supported"] = row["point"]
    return main


def compute(v, clusters):
    main = []
    detail = []
    weights = []
    omitted = []
    years = list(base.files.YEARS)
    for first, second in PAIRS:
        g = pair(v, first, second)
        info = {"kind": "common", "first": first, "second": second}
        root = estimate(g, clusters, info, "main")
        main.append(root)
        for mode in ALL[1:]:
            detail.append(estimate(g, clusters, info, mode))
        if root["decision"] == "comparable":
            weights.extend(weight_detail(g, info, root))
            omitted.append(leave_out(g, clusters, info, root["difference"], years))
    main = assess(main, detail, weights, omitted)
    out = {
        "coverage": covered(v),
        "results": main,
        "checks": detail,
        "omitted": omitted,
        "weights": weights,
    }
    return {
        k: pd.DataFrame(out[k])
        if out[k]
        else pd.DataFrame(columns=["first", "second", "kind"])
        for k in OUT
    }


def manifest():
    root = HERE.parent
    files = [
        rank.LOCK,
        HERE / "blood_pressure_meps.py",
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
    print(D, out["results"].decision.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--check", action="store_true")
    opts = cli.parse_args()
    run(opts.cache, opts.check)
