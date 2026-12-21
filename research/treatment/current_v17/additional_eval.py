"""Compare independent trial strata, never counting one control group twice."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import additional_events as data
    import metabolic_eval as earlier
    from additional_events import HERE, P, prep, publish, rank, read, stamp
    from metabolic_math import Trial, conditional, grade, holm
require_local(data, rank, earlier, prep)
D = rank.D
LABELS = prep.earlier.LABELS
MAIN, SECOND = LABELS[D]
TERM = {v[0]: k for k, v in LABELS.items()}
PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"
FILES = [
    "associations.csv",
    "omissions.csv",
    "replication.csv",
    "screens.csv",
    "exposure.csv",
    "additional_checks.csv",
    "dose.csv",
    "decisions.csv",
]
LOCK = P / "evaluation.json"
CAN = "canagliflozin"


def row(x):
    if x.status != "complete":
        return None
    return Trial(int(x.a), int(x.n), int(x.b), int(x.m))


def stats(t):
    if t.trial.duplicated().any() or (
        len(t) and (t.term.nunique() != 1 or t.against.nunique() != 1)
    ):
        raise ValueError("Check stratum or comparator")
    x = [row(r) for r in t.itertuples() if r.status == "complete"]
    v = conditional(x)
    return dict(
        listed=len(t),
        complete=len(x),
        a=sum(r.active for r in x),
        n=sum(r.n for r in x),
        b=sum(r.control for r in x),
        m=sum(r.m for r in x),
        **v,
        grade=grade(v),
    )


def sides(t):
    return t[t.series.isin(["sglt", "dpp", "glp"]) & t.against.eq("placebo")]


def combine(first, new):
    first = first.rename(columns={"group": "series"}).assign(
        against="placebo", origin="first"
    )
    extra = new.assign(origin="additional")
    if set(first.trial) & set(extra.trial):
        raise ValueError("Repeated trial")
    v = pd.concat([first, extra], ignore_index=True)
    if v.duplicated(["trial", "term"]).any():
        raise ValueError("Repeated term")
    return v


def labels(q):
    for by in ("drug", "series"):
        for name, g in q.groupby(by):
            yield by, name, g


def contrast(v):
    out = []
    leave = []
    for term, base in sides(v[v.term.isin(prep.TERMS)]).groupby("term"):
        for stage, x in (
            ("first", base[base.origin == "first"]),
            ("additional", base[base.origin == "additional"]),
            ("combined", base),
        ):
            for by, name, t in labels(x):
                k = {"term": term, "stage": stage, "unit": by, "name": name}
                out.append(dict(**k, **stats(t)))
                if stage == "first" or term not in TERM:
                    continue
                # The largest eligible trial by registered enrollment is fixed, irrespective of event counts.
                largest = (
                    t.sort_values(["enrolled", "trial"], ascending=[False, True])
                    .iloc[0]
                    .trial
                )
                for id in t.trial:
                    leave.append(
                        dict(
                            **k,
                            removed=id,
                            largest=id == largest,
                            **stats(t[t.trial != id]),
                        )
                    )
                for label, mask in [
                    ("all earlier matches", t.previous),
                    ("sotagliflozin", t.drug.eq("sotagliflozin")),
                ]:
                    leave.append(
                        dict(**k, removed=label, largest=False, **stats(t[~mask]))
                    )
    frame = pd.DataFrame(out)
    frame["project"] = frame.term.map({t: k for k, v in LABELS.items() for t in v})
    return frame, pd.DataFrame(leave)


def family(q, omitted):
    screen = q[(q.stage == "additional") & q.term.isin(TERM)].copy()
    keep = (screen.term == LABELS["copd"][0]) & (
        ((screen.unit == "drug") & screen.name.eq(CAN))
        | ((screen.unit == "series") & screen.name.eq("sglt"))
    )
    if keep.sum() != 2:
        raise ValueError("Expected two primary follow-ups")
    screen["family"] = np.where(keep, "two primary", "exploratory")
    screen["holm"] = 1.0
    for b in [keep, ~keep]:
        screen.loc[b, "holm"] = holm(screen.loc[b, "p"])
    rows = []
    for r in screen.itertuples():
        g = omitted[
            (omitted.stage == r.stage)
            & (omitted.unit == r.unit)
            & (omitted.term == r.term)
            & (omitted.name == r.name)
        ]
        sub = g[g.removed.str.startswith("NCT")]
        if len(sub) != r.listed or sub.largest.sum() != 1:
            raise ValueError("Incomplete deletion series")
        z = q[
            (q.term == LABELS[r.project][1])
            & (q.name == r.name)
            & (q.unit == r.unit)
            & (q.stage == r.stage)
        ]
        consistent = bool(sub.direction.eq(-1).all())
        rows.append(
            {
                "omissions": len(sub),
                "still_lower": int(sub.direction.eq(-1).sum()),
                "largest": sub[sub.largest].removed.item(),
                "largest_removed": sub[sub.largest].estimate.item(),
                "earlier_removed": g[
                    g.removed == "all earlier matches"
                ].estimate.item(),
                "dual_removed": g[g.removed == "sotagliflozin"].estimate.item(),
                "second_estimate": z.estimate.item(),
                "second_informative": int(z.informative.item()),
                "retained": bool(r.grade == PASS and r.holm < 0.05 and consistent),
            }
        )
    return pd.concat([screen.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def exposure(v):
    cols = [
        "origin",
        "trial",
        "drug",
        "against",
        "series",
        "term",
        "status",
        "a",
        "n",
        "b",
        "m",
    ]
    t = v[v.term.isin([data.TOTAL, data.DEATHS])][cols].copy()
    if len(t) != 194:
        raise ValueError("Incomplete safety context")

    def contrast(r):
        x = row(r)
        if not x:
            return {}
        a = x.active / x.n
        b = x.control / x.m
        return {
            "active_per_1000": 1000 * a,
            "comparison_per_1000": 1000 * b,
            "difference_per_1000": 1000 * (a - b),
        }

    return pd.concat(
        [t.reset_index(drop=True), pd.DataFrame([contrast(r) for r in t.itertuples()])],
        axis=1,
    )


def sensitivity(first, new, variants):
    checks = []
    for term, t in new[new.term.isin(prep.TERMS)].groupby("term"):
        base = sides(t)
        sg = base[base.series == "sglt"]
        xx = t[t.series == "acute"]
        extra = variants[(variants.term == term) & (variants.trial == "NCT03351478")]
        if len(xx) != 1 or len(extra) != 1 or set(extra.against) != {"placebo"}:
            raise ValueError("Missing special comparisons")
        at = sg.trial == "NCT03351478"
        for label, q in [
            ("Include acute illness", pd.concat([sg, xx])),
            ("Alternate active group", pd.concat([sg[~at], extra])),
            ("Omit dual inhibitor", sg[sg.drug != "sotagliflozin"]),
            (
                "Cardiovascular trials alone",
                sg[sg.trial.isin(["NCT01032629", "NCT01131676", "NCT01986881"])],
            ),
            ("Omit CANVAS", sg[sg.trial != "NCT01032629"]),
            (
                "Omit CANVAS from canagliflozin",
                sg[(sg.trial != "NCT01032629") & (sg.drug == CAN)],
            ),
        ]:
            checks.append(dict(term=term, comparison=label, **stats(q)))
    for term, t in sides(new[new.term.isin(data.ADVERSE + data.FLARES)]).groupby(
        "term"
    ):
        for name, sel in [
            ("SGLT", t.series == "sglt"),
            ("Canagliflozin", t.drug == CAN),
        ]:
            checks.append(dict(term=term, comparison=name, **stats(t[sel])))
    for term in prep.TERMS:
        old = first[(first.term == term) & (first.group == "sglt")]
        checks.append(
            dict(
                term=term,
                comparison="Original excluding canagliflozin",
                **stats(old[old.drug != CAN].assign(against="placebo")),
            )
        )
    return pd.DataFrame(checks)


def doses(new, variants):
    subset = new[(new.trial == "NCT01032629") & new.term.isin(prep.TERMS)]
    each = variants[(variants.trial == "NCT01032629") & variants.term.isin(prep.TERMS)]
    items = []
    for _, r in pd.concat([subset, each]).iterrows():
        items.append(
            dict(
                term=r.term,
                active=r.drug,
                against=r.against,
                status=r.status,
                **stats(pd.DataFrame([r])),
            )
        )
    return pd.DataFrame(items)


def run(check):
    new = data.frozen()
    first = data.original.frozen()
    variants = read(P / "sensitivity.csv")
    v = combine(first, new)
    trials = prep.frozen()[0][["trial", "enrolled"]]
    initial = prep.earlier.frozen()[0][["trial", "enrolled"]]
    v = v.merge(
        pd.concat([trials, initial]), on="trial", how="left", validate="many_to_one"
    )
    if v.enrolled.isna().any():
        raise ValueError("Missing trial")
    estimates, omissions = contrast(v)
    screen = family(estimates, omissions)
    primary = screen[screen.family == "two primary"]
    if len(primary) != 2 or len(screen) != 3 * (3 + sides(new).drug.nunique()):
        raise ValueError("Different adjustment family")
    chosen = screen[screen.project.eq(D)].sort_values(["unit", "name"])
    for n, t in zip(
        FILES,
        [
            estimates,
            omissions,
            primary,
            screen,
            exposure(v),
            sensitivity(first, new, variants),
            doses(new, variants),
            chosen,
        ],
        strict=True,
    ):
        publish(P / n, t, check)
    files = [
        data.LOCK,
        data.original.RECEIPT,
        HERE / "additional_eval.py",
        HERE / "metabolic_math.py",
        *[P / k for k in FILES],
    ]
    publish(LOCK, {str(f.relative_to(HERE)): stamp(f) for f in files}, check)
    print(
        D,
        chosen[
            [
                "name",
                "informative",
                "favor",
                "higher",
                "estimate",
                "p",
                "holm",
                "retained",
            ]
        ].to_string(index=False),
    )
    print(
        "Primary family",
        primary[["name", "estimate", "low", "high", "p", "holm", "retained"]].to_string(
            index=False
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
