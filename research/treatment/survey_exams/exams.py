"""Estimate descriptive, design-aware differences, never a treatment effect."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t as student

from select_users import (
    BASE,
    KEYS,
    SET,
    STUDY,
    cohorts,
    pairs,
    read_args,
    read_module,
    safe,
    save,
    sources,
)

CLUSTER = ["cycle", "SDMVSTRA", "SDMVPSU"]
STRATA = CLUSTER[:-1]


def attach(frame, x, study=STUDY):
    v = frame.merge(x, on=KEYS, how="left", validate="1:1")
    if study == "copd":

        def complete(prefix):
            return (
                v[prefix + "STAT"].eq(1)
                & v[prefix + "QFV1"].isin(["A", "B"])
                & v[prefix + "QFVC"].isin(["A", "B"])
                & v[prefix + "FEV1"].gt(0)
                & v[prefix + "FVC"].gt(0)
            )

        v["complete"] = complete("SPXN")
        v["closer"] = complete("SPXB") & (v.SPXBFEV1 / v.SPXBFVC < 0.70)
        v["y"] = v.SPXNFEV1
        v["other"] = 100 * v.SPXNFEV1 / v.SPXNFVC
    elif study == "osteo":
        v["complete"] = (
            v.DXAFMRST.eq(1) & v.DXXFMBCC.eq(0) & v.DXXOFBMD.gt(0) & v.DXXNKBMD.gt(0)
        )
        v["closer"] = v.OSQ060.eq(1)
        v["y"] = v.DXXOFBMD
        v["other"] = v.DXXNKBMD
    elif study == "alz":
        scores = v[["CFDCST1", "CFDCST2", "CFDCST3", "CFDCSR"]]
        v["complete"] = (
            v.CFDCCS.eq(1) & scores.ge(0).all(axis=1) & scores.le(10).all(axis=1)
        )
        v["closer"] = v.PFQ057.eq(1)
        v["y"] = v.CFDCSR
        v["other"] = scores.iloc[:, :3].mean(axis=1)
    else:
        raise ValueError(study)
    v.loc[~v.complete, ["y", "other"]] = np.nan
    return v


def features(v, include_language=True):
    out = {}

    def num(name, x):
        s = x.astype(float)
        out[name] = s.fillna(s.median() if s.notna().any() else 0)
        out[name + "_missing"] = s.isna()
        return out[name]

    def cat(name, x):
        for value in sorted(x.dropna().unique()):
            out[name + "_" + str(value)] = x.eq(value)
        out[name + "_unknown"] = x.isna()

    sex = v.RIAGENDR.eq(2)
    age = v.age - 65
    cat("cycle", v.cycle)
    out["age"] = age
    out["age_squared"] = age * age
    out["female"] = sex
    cat("race_ethnicity", v.RIDRETH1)
    cat("education", v.DMDEDUC2.where(v.DMDEDUC2.le(5)))
    num("income", v.INDFMPIR)
    height = num("height", v.BMXHT)
    num("bmi", v.BMXBMI)
    smoking = v.SMQ040.where(v.SMQ020.eq(1) & v.SMQ040.isin([1, 2, 3])).mask(
        v.SMQ020.eq(2), 0
    )
    cat("smoking", smoking)
    for field in (BASE["MCQ"] + " " + BASE["BPQ"] + " " + BASE["DIQ"]).split():
        out[field] = v[field].eq(1)
        out[field + "_unknown"] = ~v[field].isin(
            [1, 2] + ([3] if field == "DIQ010" else [])
        )
    out["borderline"] = v.DIQ010.eq(3)
    num("other_medicines", v.RXDCOUNT - 1)
    num("log_days", np.log(v.RXDDAYS))
    cat("container", v.RXQSEEN)
    out.update({k: v[k] for k in v.columns if k.startswith("uses_")})
    if STUDY == "copd":
        out["age_sex"] = sex * age
        out["height_sex"] = sex * (height - 165)
        never = v.SMD030.eq(0)
        out["never_regular"] = never
        former = v.SMQ040.eq(3)
        onset = num(
            "start", v.SMD030.where(v.SMD030.between(1, 79) & v.SMD030.le(v.age))
        )
        last = v.SMD055.where(v.SMD055.between(1, 79) & v.SMD055.le(v.age)).where(
            former, v.age
        )
        num(
            "duration",
            (last - onset).where(last.ge(onset) & v.SMD030.eq(onset)).mask(never, 0),
        )
        num("quit_years", v.age - last)
        current = (
            v.SMD650.where(v.SMD650.between(1, 95))
            * v.SMD641.where(v.SMD641.between(0, 30))
            / 30
        )
        num("intensity", v.SMD057.where(v.SMD057.between(1, 95)).where(former, current))
    elif STUDY == "osteo":
        cat("osteoporosis", v.OSQ060.where(v.OSQ060.isin([1, 2])))
    elif include_language:
        cat("language", v.CFALANG)
    raw = pd.DataFrame(out).astype(float)
    sd = raw.std(ddof=0)
    raw = raw.loc[:, sd.gt(1e-9)]
    if not np.isfinite(raw.values).all():
        raise ValueError("Invalid input")
    return raw


def score_fit(x, a, weight):
    """Solve weighted ridge logistic regression with sum(w)=n. Intercept is free."""
    w = weight / weight.mean()
    n, k = x.shape
    r = np.eye(k)
    r[0, 0] = 0
    b = np.zeros(k)

    def loss(b):
        eta = x @ b
        return w @ (np.logaddexp(0, eta) - a * eta) + 0.5 * b @ r @ b

    for _ in range(100):
        p = expit(x @ b)
        grad = x.T @ (w * (p - a)) + r @ b
        h = (x.T * (w * p * (1 - p))) @ x + r
        if np.max(np.abs(grad)) < 1e-8 * max(1, n / 100):
            break
        step = np.linalg.solve(h, grad)
        u = 1.0
        while loss(b - u * step) > loss(b) - 1e-4 * u * grad @ step + 1e-12:
            u *= 0.5
            if u < 1e-9:
                raise ValueError("score search stalled")
        b -= u * step
    else:
        raise ValueError("score model did not converge")
    # With a perturbation of one raw survey weight, the penalty on the
    # unnormalized-weight scale changes by that weight times ridge / n.
    score = (w * (a - p))[:, None] * x - (w / n)[:, None] * (r @ b)
    return w, p, score, h


def linearize(x, a, y, fit):
    w, p, score, h = fit
    treated = w * a * (1 - p)
    ref = w * (1 - a) * p
    mt = treated @ y / treated.sum()
    mr = ref @ y / ref.sum()
    it = treated * (y - mt) / treated.sum()
    ir = ref * (y - mr) / ref.sum()
    derivative = -x.T @ (it * p + ir * (1 - p))
    return mt, mr, it - ir + score @ np.linalg.solve(h, derivative)


def design(v, clusters, contrib=None):
    g = v.groupby(CLUSTER)
    df = g.ngroups - v.groupby(STRATA).ngroups
    if contrib is None:
        return df
    sums = (
        v[CLUSTER]
        .assign(influence=contrib)
        .groupby(CLUSTER, as_index=False)
        .influence.sum()
    )
    psu = clusters.merge(sums, on=CLUSTER, how="left", validate="1:1")
    if psu.influence.count() != len(sums):
        raise ValueError("Missing design cluster")
    psu.influence = psu.influence.fillna(0)
    by = psu.groupby(STRATA).influence
    m = by.transform("size")
    se = np.sqrt(((psu.influence - by.transform("mean")) ** 2 * m / (m - 1)).sum())
    return df, se


def standard(raw):
    z = (raw - raw.mean()) / raw.std(ddof=0)
    return np.column_stack([np.ones(len(z)), z.to_numpy()])


def effective(w):
    return w.sum() ** 2 / (w @ w)


def balance(raw, a, w, ow):
    data = raw.to_numpy()
    d = a == 1

    def gap(w):
        wt = w[d] / w[d].sum()
        wr = w[~d] / w[~d].sum()
        return wt @ data[d] - wr @ data[~d]

    # Fixed denominator is the RMS of two within-group SDs before overlap weighting.
    def var(x, w):
        w = w / w.sum()
        return w @ ((x - w @ x) ** 2)

    scale = np.sqrt((var(data[d], w[d]) + var(data[~d], w[~d])) / 2)
    # A nonconstant covariate with no within-group variation separates the groups.
    scale[scale < 1e-9] = 1e-9
    return pd.DataFrame(
        {
            "factor": raw.columns,
            "before": np.abs(gap(w) / scale),
            "after": np.abs(gap(ow) / scale),
        }
    )


def check(v, clusters, mode, diagnostics):
    small = mode in {"earlier", "later"}
    n, minpsu, mineff, mindf, limit = (
        (20, 8, 12, 8, 0.15) if small else (40, 12, 30, 12, 0.10)
    )
    if mode == "year":
        v = v[v.RXDDAYS >= 365]
    if small:
        v = v[v.cycle.isin(list(SET["split"])).eq(mode == "earlier")]
    v = v[v.complete].copy()
    groups = [v[v["first"].eq(a)] for a in [1, 0]]
    row = {
        "check": mode,
        "first_n": safe(len(groups[0])),
        "second_n": safe(len(groups[1])),
    }
    if min(map(len, groups)) < n:
        return {**row, "decision": "few exams"}
    psu = [g.groupby(CLUSTER).ngroups for g in groups]
    df = design(v, clusters)
    row.update(first_clusters=safe(psu[0]), second_clusters=safe(psu[1]), df=df)
    if min(psu) < minpsu or df < mindf:
        return {**row, "decision": "few clusters"}
    raw = features(v)
    x = standard(raw)
    a = v["first"].to_numpy()
    y = v.y.to_numpy()
    fit = score_fit(x, a, v.weight.to_numpy())
    w, p = fit[:2]
    ow = w * np.where(a == 1, 1 - p, p)
    eff = [effective(ow[a == k]) for k in [1, 0]]
    stat = balance(raw, a, w, ow)
    if mode == "all":
        diagnostics.append(
            stat.assign(first=groups[0].drug.iloc[0], second=groups[1].drug.iloc[0])
        )
    row.update(
        first_effective=eff[0],
        second_effective=eff[1],
        before=stat.before.max(),
        after=stat.after.max(),
        least_balanced=stat.loc[stat.after.idxmax(), "factor"],
    )
    if min(eff) < mineff:
        return {**row, "decision": "little overlap"}
    if stat.after.max() > limit:
        return {**row, "decision": "groups differ"}
    mt, mr, influence = linearize(x, a, y, fit)
    df, se = design(v, clusters, influence)
    if not np.isfinite(se) or se <= 0:
        raise ValueError("Invalid standard error")
    diff = mt - mr
    width = se * student.ppf(0.975, df)

    def delta(z, wt):
        return np.average(z[a == 1], weights=wt[a == 1]) - np.average(
            z[a == 0], weights=wt[a == 0]
        )

    return {
        **row,
        "decision": "comparable",
        "unadjusted": delta(y, w),
        "first_mean": mt,
        "second_mean": mr,
        "difference": diff,
        "low": diff - width,
        "high": diff + width,
        "se": se,
        "p": 2 * student.sf(abs(diff / se), df),
        "second_measure": delta(v.other.to_numpy(), ow),
    }


def missing_exam(v):
    """Stress estimated direction under two opposing shifts in unobserved exams."""
    raw = features(v, False)
    a = v["first"].to_numpy()
    w, p, _, _ = score_fit(standard(raw), a, v.weight.to_numpy())
    ow = w * np.where(a == 1, 1 - p, p)
    ok = v.complete.to_numpy()
    y = v.y.to_numpy()
    mu = np.average(y[ok], weights=ow[ok])
    sd = np.sqrt(np.average((y[ok] - mu) ** 2, weights=ow[ok]))

    def summary(k):
        seen = (a == k) & ok
        return np.average(y[seen], weights=ow[seen]), 1 - ow[seen].sum() / ow[
            a == k
        ].sum()

    m1, f1 = summary(1)
    m0, f0 = summary(0)
    width = 0.5 * sd * (f1 + f0)
    return {"missing_low": m1 - m0 - width, "missing_high": m1 - m0 + width}


def missing_table(v, first, second):
    # No detailed profiles when a category or its complement is sparse.
    out = []
    for flag, g in v.groupby("first"):
        name = first if flag == 1 else second
        for key, col in [
            ("all", pd.Series("all", index=g.index)),
            ("age", g.age // 10 * 10),
            (
                "education",
                g.DMDEDUC2.map(
                    {
                        1: "below high school",
                        2: "below high school",
                        3: "high school",
                        4: "above high school",
                        5: "above high school",
                    }
                ),
            ),
            ("sex", g.RIAGENDR),
            ("race", g.RIDRETH1),
        ]:
            for value, frame in g.groupby(col):
                n = len(frame)
                seen = frame.complete.sum()
                if key != "all" and min(n - seen, seen, len(g) - n) < 10:
                    continue
                out.append(
                    {
                        "drug": name,
                        "variable": key,
                        "category": value,
                        "users": safe(n),
                        "complete": safe(seen),
                        "missing": safe(n - seen),
                        "weighted_complete": np.average(
                            frame.complete, weights=frame.weight
                        )
                        if min(seen, n - seen) >= 10
                        else "",
                    }
                )
    return out


def holm(p):
    p = np.array(p, dtype=float)
    sort = np.argsort(p)
    out = np.empty(len(p))
    out[sort] = np.minimum(1, np.maximum.accumulate(p[sort] * np.arange(len(p), 0, -1)))
    return out


def run(selected, users, exam, clusters):
    detail = []
    summary = []
    balance_tables = []
    missing = []
    for r in selected.itertuples():
        entry = {
            "group": r.group,
            "first": r.first,
            "second": r.second,
            "primary": r.primary,
        }
        if not r.selected:
            summary.append({**entry, "decision": "few users"})
            continue
        v = attach(users[r.first], exam)
        missing.extend(missing_table(v, r.first, r.second))
        checks = {
            k: check(v, clusters, k, balance_tables)
            for k in ["all", "year", "earlier", "later"]
        }
        row = {**entry, **checks["all"]}
        for key in ["first", "second"]:
            closer = v[v["first"].eq(int(key == "first")) & v.closer & v.complete]
            row[key + "_closer"] = safe(len(closer))
        for record in checks.values():
            detail.append({**entry, **record})
        if row["decision"] == "comparable":
            row.update(missing_exam(v))
            expected = np.sign(row["difference"])
            for mode in ["year", "earlier", "later"]:
                row[mode] = checks[mode].get("difference", "")
            row["direction_holds"] = int(
                expected != 0
                and all(
                    row[k] != "" and np.sign(row[k]) == expected
                    for k in [
                        "year",
                        "earlier",
                        "later",
                        "second_measure",
                        "missing_low",
                        "missing_high",
                    ]
                )
            )
        summary.append(row)
    out = pd.DataFrame(summary)
    adjusted = holm([r.get("p", 1) for r in summary])
    supported = out.decision.eq("comparable")
    out["holm"] = np.where(supported, adjusted, np.nan)
    out["follow"] = out.apply(
        lambda r: int(
            r.decision == "comparable"
            and r.holm < 0.05
            and r.low * r.high > 0
            and r.direction_holds == 1
        ),
        axis=1,
    )
    return {
        "results": out.drop(columns=["check"]),
        "details": pd.DataFrame(detail),
        "balance": pd.concat(balance_tables, ignore_index=True),
        "response": pd.DataFrame(missing).drop_duplicates().reset_index(drop=True),
    }


def main():
    args = read_args()
    sources(args)
    people, rx, clusters = cohorts(args.cache)
    selected, users = pairs(people, rx)
    save(selected, "pairs")
    exam = read_module(args.cache, SET["exam"])
    tables = run(selected, users, exam, clusters)
    for name, frame in tables.items():
        save(frame, name, args.write)
    print(STUDY, tables["results"].decision.value_counts().to_dict())


if __name__ == "__main__":
    main()
