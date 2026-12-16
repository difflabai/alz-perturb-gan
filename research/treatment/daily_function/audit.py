"""Post hoc diagnostics for the three prespecified primary contrasts."""

import json

import numpy as np
import pandas as pd

from cohorts import contrasts
from compare import (
    balance,
    design,
    effective,
    endpoints,
    features,
    holm,
    linearize,
    score_fit,
    standard,
)
from files import EXAM, HERE, SET, STUDY, args, inputs, save, verify


def subset(v, method):
    raw = features(v)
    if method == "basic":
        return raw[[c for c in raw if c.startswith(("age", "year_", "SEX_"))]]
    if method == "no_panel":
        return raw[[c for c in raw if not c.startswith("year_")]]
    if method == "calendar":
        return raw[["age", "age_squared"]].assign(year=v.year)
    if method == "no_medicine":
        return raw[
            [
                c
                for c in raw
                if not c.startswith(
                    (
                        "uses_",
                        "other_medicines",
                        "years_on",
                        "previous_year",
                        "linked",
                        "multiple_purchases",
                    )
                )
            ]
        ]
    return raw


def fit(v, method, clusters):
    raw = features(v)
    x = standard(subset(v, method))
    a = v["first"].to_numpy()
    y = v.score.to_numpy()
    survey = v.weight.to_numpy()
    w = survey if method != "equal" else np.ones(len(y))
    fit = score_fit(x, a, w)
    p = fit[1]
    ow = w * np.where(a, 1 - p, p)
    mt, mr, inf = linearize(x, a, y, fit)
    _, se = design(v, clusters, inf)
    b = balance(raw, a, w, ow)
    return {
        "method": method,
        "first_pct": mt,
        "second_pct": mr,
        "difference": mt - mr,
        "se": se,
        "first_eff": effective(ow[a == 1]),
        "second_eff": effective(ow[a == 0]),
        "max_share": max(ow[a == k].max() / ow[a == k].sum() for k in [0, 1]),
        "before": b.before.max(),
        "after": b.after.max(),
        "worst": b.loc[b.after.idxmax(), "factor"],
    }


def stress(people, rx, clusters):
    _, users = contrasts(people, rx)
    v = users[SET["primary"]]
    at_risk, outcome = endpoints(v, "main")
    valid = at_risk & outcome.notna()
    x = v.loc[valid].copy().assign(score=100 * outcome[valid].astype(float))
    test = [
        fit(x, m, clusters)
        for m in ["original", "basic", "no_panel", "no_medicine", "equal"]
    ]
    # Same users and baseline for a second outcome wherever possible.
    other_at_risk, other = endpoints(v, "related")
    mask = valid & other_at_risk & other.notna()
    both = v[mask].copy()
    common = []
    for name, z in [("original", outcome), ("related", other)]:
        sample = both.assign(score=100 * z[mask].astype(float))
        enough = True
        for arm in [1, 0]:
            g = sample[sample["first"].eq(arm)]
            count = g.score.gt(0).sum()
            enough &= min(count, len(g) - count) >= 10 and len(g) >= 40
        if not enough:
            common.append({"measure": name, "decision": "few outcomes"})
            continue
        f = fit(sample, "original", clusters)
        if min(f["first_eff"], f["second_eff"]) < 25 or f["after"] > 0.15:
            common.append({"measure": name, "decision": "little overlap"})
            continue
        common.append(
            dict(
                measure=name,
                first_n=int((sample["first"] == 1).sum()),
                second_n=int((sample["first"] == 0).sum()),
                decision="estimated",
                **f,
            )
        )
    # Do not export any single person or sampling location estimates.
    omission = []
    for year in sorted(x.year.unique()):
        z = x[x.year.ne(year)]
        if (
            z.groupby("first")
            .score.apply(lambda s: min(s.eq(0).sum(), s.gt(0).sum()))
            .min()
            < 10
        ):
            continue
        omission.append(fit(z, "original", clusters)["difference"])
    drop = [
        {"panels": len(omission), "minimum": min(omission), "maximum": max(omission)}
    ]
    return {
        "weighting": pd.DataFrame(test),
        "same_users": pd.DataFrame(common),
        "influence": pd.DataFrame(drop),
    }


def crosswalk():
    table = pd.read_csv(HERE / "results.csv", keep_default_na=False)
    older = pd.read_csv(EXAM / "results.csv", keep_default_na=False)
    full = pd.read_csv(EXAM / "medicines.csv", keep_default_na=False)
    comp = table[table.decision == "comparable"]
    terms = set(comp["first"]) | set(comp["second"])
    full["followed"] = full.name.isin(terms).astype(int)
    full["first_survey"] = full.compared
    full["any_survey"] = full[["followed", "first_survey"]].max(axis=1)
    full["added"] = full.followed * (1 - full.first_survey)
    full["first_outside"] = (
        full.added * full.gap * (1 - full.cell_test) * (1 - full.trial_link)
    )
    full["followed_with"] = full.name.map(
        lambda n: "|".join(
            r.second if n == r.first else r.first
            for r in comp.itertuples()
            if n in (r.first, r.second)
        )
    )
    joint = table[["first", "second", "primary", "decision"]].merge(
        older[["first", "second", "decision"]].rename(
            columns={"decision": "exam_decision"}
        ),
        on=["first", "second"],
        validate="1:1",
    )
    assert len(joint) == len(table) == len(older)
    joint["added_pair"] = (
        joint.decision.eq("comparable") & joint.exam_decision.ne("comparable")
    ).astype(int)
    picks = []
    for path in [
        "2026-12-15-products",
        "2026-12-16-order-ten",
        "2026-12-16-order-lower",
    ]:
        ranks = json.loads(
            (HERE.parents[1] / "rounds" / path / "picks.json").read_text()
        )
        for model, keys in ranks.items():
            u = full[full.key.isin(keys)]
            assert len(u) == len(keys)
            picks.append(
                {
                    "panel": path,
                    "model": model,
                    "total": len(u),
                    "exam": int(u.first_survey.sum()),
                    "followed": int(u.followed.sum()),
                    "either": int(u.any_survey.sum()),
                    "added": int(u.added.sum()),
                }
            )
    return {"coverage": joint, "medicines": full, "picks": pd.DataFrame(picks)}


def combined():
    all_rows = pd.read_csv(HERE / "family.csv", keep_default_na=False)
    latest = pd.read_csv(HERE / "results.csv", keep_default_na=False)
    mine = all_rows[all_rows.study == STUDY]
    if (
        len(all_rows) != 68
        or mine["first"].tolist() != latest["first"].tolist()
        or mine.p.tolist() != latest.p.tolist()
    ):
        raise ValueError("Combined analysis must agree with local estimates")
    adj = holm([float(p) if p != "" else 1 for p in all_rows.p])
    out = all_rows.copy()
    out["holm_all"] = np.where(all_rows.p.ne(""), adj, np.nan)
    return out


if __name__ == "__main__":
    a = args()
    verify(a.cache, a.download)
    save(combined(), "adjusted", a.write)
    for name, t in crosswalk().items():
        save(t, name, a.write)
    for name, t in stress(*inputs(a.cache, follow=True)).items():
        save(t, name, a.write)
    print(STUDY, "coverage and sensitivities verified")
