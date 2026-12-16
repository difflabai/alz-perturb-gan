"""Compare later outcomes from existing MEPS panels. Statistical estimates only."""

import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student

from cohorts import ability, contrasts, eligible, safe
from files import EXAM, KEY, STUDY, args, inputs, save, verify

sys.path.insert(0, str(EXAM))
from exams import (
    CLUSTER,
    balance,
    design,
    effective,
    holm,
    linearize,
    score_fit,
    standard,
)


def features(v):
    out = {}

    def num(key, s):
        x = s.astype(float)
        out[key] = x.fillna(x.median() if x.notna().any() else 0.0)
        out[key + "_unknown"] = x.isna()

    def cat(key, s):
        s = s.where(s.ge(0))
        for value in sorted(s.dropna().unique()):
            out[key + "_" + str(int(value))] = s.eq(value)
        out[key + "_unknown"] = s.isna()

    num("age", v.age)
    num("age_squared", (v.age - 65) ** 2)
    for key in [
        "year",
        "SEX",
        "REGION1",
        "RACEAX",
        "RACEBX",
        "RACEWX",
        "HISPANX",
        "MARRY1X",
        "school",
        "RTHLTH1",
        "MNHLTH1",
        "POVCATY1",
        "INSCOVY1",
    ]:
        cat(key, v[key])
    for key in [
        "HIBPDXY1",
        "CHOLDXY1",
        "ARTHDXY1",
        "CHDDXY1",
        "MIDXY1",
        "STRKDXY1",
        "EMPHDXY1",
        "ASTHDXY1",
        "CHBRON1",
        "CANCERY1",
        "WLKLIM1",
        "IADLHP1",
        "ADLHLP1",
        "COGLIM1",
        "diabetes",
    ]:
        out[key] = v[key].eq(1)
        out[key + "_unknown"] = ~v[key].isin([1, 2])
    cat("stairs", ability(v, "STPDIF", 1))
    cat("walking", ability(v, "WLKDIF", 1))
    if STUDY == "osteo":
        out["osteoporosis"] = v.bone
    num("other_medicines", v.med_count - 1)
    num("years_on", np.log1p(v.year - v.start))
    out["previous_year"] = v.prior
    out["multiple_purchases"] = v.orders.ge(2)
    out["linked"] = v.matched
    out.update({k: v[k] for k in v if k.startswith("uses_")})
    raw = pd.DataFrame(out).astype(float)
    return raw.loc[:, raw.std(ddof=0) > 1e-9]


def endpoints(v, mode, study=STUDY):
    if study == "alz":
        if mode == "related":
            return v.DFCOG2.eq(2) & v.year.ge(2013), v.DFCOG4.eq(1).where(
                v.DFCOG4.isin([1, 2])
            )
        return v.COGLIM1.eq(2), v.COGLIM3.eq(1).where(v.COGLIM3.isin([1, 2]))
    if study == "copd":
        key = "WLKDIF" if mode == "related" else "STPDIF"
        base = (v.EMPHDXY1.eq(1) | v.CHBRON1.eq(1)) & ability(v, key, 1).eq(1)
        after = ability(v, key, 3)
        return base, after.gt(1).where(after.notna())
    if study != "osteo":
        raise ValueError(study)
    after = v.after_limb if mode == "related" else v.after_fracture
    return v.fracture.eq(0), after.where(v.ALL5RDS.eq(1))


def estimate(v, clusters, mode):
    primary = mode == "main"
    nmin, psumin, effmin, dfmin, limit = (
        (80, 12, 45, 12, 0.1) if primary else (40, 8, 25, 8, 0.15)
    )
    at_risk, y = endpoints(v, mode)
    if mode == "main" and not at_risk.equals(eligible(v)):
        raise ValueError("Population changed")
    if mode == "earlier":
        at_risk &= v.year.lt(2016)
    if mode == "later":
        at_risk &= v.year.ge(2016)
    if mode == "sustained":
        at_risk &= v.sustained
    if mode == "both":
        at_risk &= v.repeat2
    if mode == "recent":
        at_risk &= v.start.eq(v.year)
    if mode == "women":
        at_risk &= v.SEX.eq(2)
    if mode == "pharmacy":
        at_risk &= v.matched.eq(1)
    if mode == "all_rounds":
        at_risk &= v.ALL5RDS.eq(1)
    frame = v[at_risk & y.notna()].copy()
    frame["outcome"] = 100 * y.loc[frame.index].astype(float)
    row = {"check": mode}
    counts = []
    events = []
    negatives = []
    for arm, side in [(1, "first"), (0, "second")]:
        users = v.loc[at_risk & v["first"].eq(arm)]
        g = frame[frame["first"].eq(arm)]
        row[side + "_start"] = safe(len(users))
        row[side + "_n"] = safe(len(g))
        counts.append(len(g))
        events.append(int(g.outcome.gt(0).sum()))
        negatives.append(int(g.outcome.eq(0).sum()))
        if primary:
            row[side + "_sustained"] = safe(int(g.sustained.sum()))
            row[side + "_matched"] = safe(int(g.matched.sum()))
            if STUDY == "osteo":
                row[side + "_diagnosed"] = safe(g.bone.sum())
            if STUDY == "copd":
                row[side + "_emphysema"] = safe(g.EMPHDXY1.eq(1).sum())
                row[side + "_smoking_report"] = safe(g.ADSMOK2.isin([1, 2]).sum())
                row[side + "_smokes"] = safe(g.ADSMOK2.eq(1).sum())

    def stop(why):
        return {**row, "decision": why}

    if min(counts) < nmin:
        return stop("few people")
    if min(events + negatives) < 10:
        return stop("few outcomes")
    psu = [frame[frame["first"].eq(arm)].groupby(CLUSTER).ngroups for arm in [1, 0]]
    df = design(frame, clusters)
    if min(psu) < psumin or df < dfmin:
        return stop("few clusters")
    row.update(df=df, first_clusters=psu[0], second_clusters=psu[1])
    raw = features(frame)
    x = standard(raw)
    a = frame["first"].to_numpy()
    z = frame.outcome.to_numpy()
    fit = score_fit(x, a, frame.weight.to_numpy())
    w, p = fit[:2]
    ow = w * np.where(a, 1 - p, p)
    eff = [effective(ow[a == arm]) for arm in [1, 0]]
    b = balance(raw, a, w, ow)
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
    mt, mr, contrib = linearize(x, a, z, fit)
    df, se = design(frame, clusters, contrib)
    if not np.isfinite(se) or se <= 0:
        raise ValueError("Invalid standard error")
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


def run(people, rx, design):
    selected, users = contrasts(people, rx)
    save(selected, "pairs", False)
    repeats = (
        rx.loc[rx.PURCHRD == 2, KEY + ["drug"]].drop_duplicates().assign(repeat2=True)
    )
    summary = []
    detail = []
    for r in selected.itertuples():
        pair = {
            "first": r.first,
            "second": r.second,
            "primary": r.primary,
            "group": r.group,
        }
        if not r.selected:
            summary.append({**pair, "decision": "few users"})
            continue
        v = users[r.first].merge(repeats, how="left", on=KEY + ["drug"], validate="1:1")
        v.repeat2 = v.repeat2.fillna(False)
        required = ["earlier", "later", "sustained", "related"]
        optional = (
            ["pharmacy"]
            + (["women"] if STUDY == "osteo" else ["all_rounds"])
            + (["both", "recent"] if STUDY == "alz" else [])
        )
        results = {m: estimate(v, design, m) for m in ["main", *required, *optional]}
        for res in results.values():
            detail.append({**pair, **res})
        row = {**pair, **results["main"]}
        for mode in [*required, *optional]:
            row[mode] = results[mode].get("difference", "")
        if row["decision"] == "comparable":
            sign = np.sign(row["difference"])
            row["direction_holds"] = int(
                sign != 0
                and all(row[k] != "" and np.sign(row[k]) == sign for k in required)
            )
        summary.append(row)
    adjusted = holm([r.get("p", 1) for r in summary])
    for r, padj in zip(summary, adjusted):
        supported = r["decision"] == "comparable"
        r["holm"] = padj if supported else ""
        r["follow"] = int(
            supported
            and padj < 0.05
            and r["low"] * r["high"] > 0
            and r["direction_holds"] == 1
        )
    return {
        "results": pd.DataFrame(summary).drop(columns="check"),
        "details": pd.DataFrame(detail),
    }


if __name__ == "__main__":
    a = args()
    verify(a.cache, a.download)
    tables = run(*inputs(a.cache, follow=True))
    for name, table in tables.items():
        save(table, name, a.write)
    print(STUDY, tables["results"].decision.value_counts().to_dict())
