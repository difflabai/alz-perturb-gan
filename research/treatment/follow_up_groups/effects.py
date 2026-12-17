"""Keep survey comparisons apart from laboratory results and trial outcomes."""

import importlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student

from baseline import (
    HERE,
    KEY,
    STUDY,
    args,
    assemble,
    eligible,
    inputs,
    safe,
    save,
    verify,
)
from followup import supplement

# The previous weighting model and survey design are unchanged.
sys.path.insert(0, str(HERE.parent / "daily_function"))
previous = importlib.import_module("compare")
exams = importlib.import_module("exams")
ability = previous.ability
MORE = {
    "copd": ["urgent", "all_hospitals", "broad", "stairs", "without_use"],
    "osteo": ["limb", "women", "women_bone", "no_coronary", "stairs", "without_use"],
    "alz": ["assistance", "severe", "mental_health"],
}
RELATED = {"copd": "urgent", "osteo": "limb", "alz": "assistance"}[STUDY]


def endpoint(x, mode):
    at_risk = eligible(x)
    if mode == "early":
        at_risk &= x.year.lt(2016)
    if mode == "late":
        at_risk &= x.year.ge(2016)
    if mode == "sustained":
        at_risk &= x.sustained
    if mode == "again":
        at_risk &= x.repeat2
    if mode in ["women", "women_bone"]:
        at_risk &= x.SEX.eq(2)
    if mode == "women_bone":
        at_risk &= x.bone.eq(1)
    if mode == "no_coronary":
        at_risk &= x.CHDDXY1.eq(2) & x.MIDXY1.eq(2)
    if mode == "mental_health":
        at_risk &= x.MNHLTH1.isin([4, 5])
    if mode == "stairs":
        at_risk &= ability(x, "STPDIF", 1).eq(1)
        y = ability(x, "STPDIF", 3)
        return at_risk, y.gt(1).where(y.notna())
    if mode == "assistance":
        at_risk &= x.ADLHLP1.eq(2) & x.IADLHP1.eq(2)
        known = x.ADLHLP3.isin([1, 2]) & x.IADLHP3.isin([1, 2])
        return at_risk, (x.ADLHLP3.eq(1) | x.IADLHP3.eq(1)).where(known)
    if mode == "severe":
        at_risk &= x.year.ge(2013) & x.DFCOG2.eq(2)
        return at_risk, x.DFCOG4.eq(1).where(x.DFCOG4.isin([1, 2]))
    if STUDY == "alz":
        return at_risk, x.COGLIM3.eq(1).where(x.COGLIM3.isin([1, 2]))
    if STUDY == "osteo":
        y = x.after_limb if mode == "limb" else x.after_fracture
    elif mode == "urgent":
        y = x.after_urgent
    elif mode == "all_hospitals":
        y = x.IPDISY2.gt(0).where(x.IPDISY2.ge(0))
    elif mode == "broad":
        y = x.after_broad_admission
    else:
        y = x.after_admitted
    return at_risk, y.where(x.ALL5RDS.eq(1))


def factors(x, mode):
    base = previous.features(x)
    if STUDY != "alz" and mode not in ("stairs", "without_use"):
        for k in ("IPDISY1", "ERTOTY1"):
            base[k] = x[k].gt(0)
            base[k + "_unknown"] = x[k].lt(0)
        if STUDY == "copd":
            for k in ("before_lung", "before_admitted", "before_urgent"):
                base[k] = x[k]
    if STUDY == "copd":
        base["smoking"] = x.ADSMOK2.eq(1)
        base["unknown_smoking"] = ~x.ADSMOK2.isin([1, 2])
    base = base.astype(float)
    if not np.isfinite(base.values).all():
        raise ValueError("Incomplete features")
    return base.loc[:, base.std(ddof=0) > 1e-9]


def estimate(v, clusters, mode, info):
    main = mode == "main"
    nmin, psumin, effmin, dfmin, limit = (
        (80, 12, 45, 12, 0.10) if main else (40, 8, 25, 8, 0.15)
    )
    at_risk, y = endpoint(v, mode)
    frame = v[at_risk & y.notna()].copy()
    if frame.duplicated(KEY).any():
        raise ValueError("Duplicate person")
    frame["outcome"] = 100 * y.loc[frame.index].astype(float)
    row = {**info, "check": mode}
    counts = []
    pre = []
    events = []
    nonevents = []
    for k, s in [(1, "first"), (0, "second")]:
        g = frame[frame["first"].eq(k)]
        users = int((at_risk & v["first"].eq(k)).sum())
        pre.append(users)
        counts.append(len(g))
        events.append(int(g.outcome.eq(100).sum()))
        nonevents.append(int(g.outcome.eq(0).sum()))
        if events[-1] + nonevents[-1] != len(g):
            raise ValueError("Not binary")
        row[s + "_start"] = safe(users)
        row[s + "_n"] = safe(len(g))
        if main and info["kind"] == "group":
            row[s + "_sustained"] = safe(g.sustained.sum())
            row[s + "_again"] = safe(g.repeat2.sum())
            if STUDY == "copd":
                row[s + "_emphysema"] = safe(g.EMPHDXY1.eq(1).sum())
                row[s + "_smoking_report"] = safe(g.ADSMOK2.isin([1, 2]).sum())
                row[s + "_smokes"] = safe(g.ADSMOK2.eq(1).sum())
                row[s + "_previous_admission"] = safe(g.before_admitted.sum())
                row[s + "_previous_urgent"] = safe(g.before_urgent.sum())
            if STUDY == "osteo":
                row[s + "_bone"] = safe(g.bone.sum())

    def stop(reason):
        return {**row, "decision": reason}

    if main and min(pre) < 100:
        return stop("few users")
    if min(counts) < nmin:
        return stop("few people")
    if min(events + nonevents) < 10:
        return stop("few outcomes")
    psu = [frame[frame["first"].eq(k)].groupby(exams.CLUSTER).ngroups for k in [1, 0]]
    df = exams.design(frame, clusters)
    if min(psu) < psumin or df < dfmin:
        return stop("few clusters")
    row.update(df=df, first_clusters=psu[0], second_clusters=psu[1])
    raw = factors(frame, mode)
    x = exams.standard(raw)
    a = frame["first"].to_numpy()
    z = frame.outcome.to_numpy()
    fit = exams.score_fit(x, a, frame.weight.to_numpy())
    w, p = fit[:2]
    ow = w * np.where(a, 1 - p, p)
    eff = [exams.effective(ow[a == arm]) for arm in [1, 0]]
    b = exams.balance(raw, a, w, ow)
    row.update(
        first_effective=eff[0],
        second_effective=eff[1],
        before=b.before.max(),
        after=b.after.max(),
        worst=b.loc[b.after.idxmax(), "factor"],
    )
    if min(eff) < effmin:
        return stop("little overlap")
    if b.after.max() > limit:
        return stop("groups differ")
    mt, mr, contrib = exams.linearize(x, a, z, fit)
    df, se = exams.design(frame, clusters, contrib)
    if not np.isfinite(se) or se <= 0:
        raise ValueError("Invalid uncertainty")
    diff = mt - mr
    margin = student.ppf(0.975, df) * se
    unadjusted = np.average(z[a == 1], weights=w[a == 1]) - np.average(
        z[a == 0], weights=w[a == 0]
    )
    row.update(
        first_events=events[0],
        second_events=events[1],
        unadjusted=unadjusted,
        first_pct=mt,
        second_pct=mr,
        difference=diff,
        low=diff - margin,
        high=diff + margin,
        se=se,
        p=2 * student.sf(abs(diff / se), df),
        decision="comparable",
    )
    return row


def assess(summary, detail):
    for v, adj in zip(
        summary, exams.holm([r.get("p", 1.0) for r in summary]), strict=True
    ):
        v["holm"] = adj if "p" in v else ""
        v["follow"] = 0
    for root in summary:
        if root["kind"] != "group":
            continue
        n = root["first"]
        other = next(q for q in summary if q["first"] == n and q["kind"] == "largest")
        checks = [other] + [
            s
            for s in detail
            if s["first"] == n
            and s["second"] == "group"
            and (
                s["check"] in ("early", "late", "sustained", RELATED)
                or s["check"].startswith("omit ")
            )
        ]
        missing = [s for s in checks if s["decision"] != "comparable"]
        flip = [
            s
            for s in checks
            if "difference" in s and s["difference"] * root.get("difference", 0) <= 0
        ]
        root["checks_required"] = len(checks)
        root["checks_unavailable"] = len(missing)
        root["checks_disagree"] = len(flip) if "p" in root else ""
        root["follow"] = int(
            "p" in root
            and root["holm"] < 0.05
            and not flip
            and not missing
            and root["low"] * root["high"] > 0
        )
    return pd.DataFrame(summary), pd.DataFrame(detail)


def run(cache, write):
    people, rx, clusters = inputs(cache, True)
    people = supplement(cache, people)
    rows, samples = assemble(people, rx)
    save(rows, "groups", False)
    summary = []
    detail = []
    for (first, second), (meta, s) in samples.items():
        base = {k: meta[k] for k in ("first", "second", "kind", "medicines")}
        summary.append(estimate(s, clusters, "main", base))
        if meta["kind"] != "group" and not meta["ready"]:
            continue
        for mode in ["early", "late", "sustained", "again", *MORE[STUDY]]:
            detail.append(estimate(s, clusters, mode, base))
        if second == "group":
            for name in meta["medicines"].split("|"):
                detail.append(
                    estimate(s[~s.drug.eq(name)], clusters, "omit " + name, base)
                )
    a, b = assess(summary, detail)
    save(a, "results", write)
    save(b, "checks", write)
    print(
        STUDY,
        a[["first", "second", "first_n", "second_n", "decision", "follow"]].to_string(
            index=False
        ),
    )


if __name__ == "__main__":
    a = args()
    verify(a.cache, a.download)
    run(a.cache, a.write)
