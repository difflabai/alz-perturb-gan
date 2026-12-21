"""Grade all preselected drugs. Keep missing terms out of denominators and preserve trial strata."""

import argparse

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import metabolic_events as data
    from metabolic_events import HERE, P, prep, publish, stamp
    from metabolic_events import ranking as rank
    from metabolic_math import Trial, conditional, grade, holm
require_local(data, rank, prep)
D = prep.D
PRIMARY, OTHER = prep.LABELS[D]
STORE = P / "evaluation.json"
FILES = [
    "fractions.csv",
    "odds.csv",
    "omissions.csv",
    "multiplicity.csv",
    "picks.csv",
    "comparison.csv",
    "decisions.csv",
]
PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"


def arm(row):
    if row.status != "complete":
        return None
    return Trial(*[int(getattr(row, k)) for k in ["a", "n", "b", "m"]])


def percentages(counts):
    out = []
    for row in counts.itertuples():
        t = arm(row)
        if t is None:
            out.append({})
        else:
            a = 1000 * t.active / t.n
            b = 1000 * t.control / t.m
            out.append(
                {
                    "active_per_1000": a,
                    "control_per_1000": b,
                    "difference_per_1000": a - b,
                    "direction": t.direction,
                    "informative": t.useful,
                }
            )
    return pd.concat([counts.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def one(t):
    records = [arm(row) for row in t.itertuples() if row.status == "complete"]
    z = conditional(records)
    return dict(
        listed=len(t),
        complete=len(records),
        a=sum(r.active for r in records),
        n=sum(r.n for r in records),
        b=sum(r.control for r in records),
        m=sum(r.m for r in records),
        **z,
        grade=grade(z),
    )


def combine(counts):
    estimates = []
    dropped = []
    for term, q in counts.groupby("term"):
        if term not in prep.TERMS:
            continue
        for key in ["drug", "group"]:
            for value, t in q.groupby(key):
                row = {"term": term, "unit": key, "name": value}
                estimates.append(dict(**row, **one(t)))
                if term not in (PRIMARY, OTHER):
                    continue
                seen = t.previous
                for id in t.trial:
                    subset = t[~t.trial.eq(id)]
                    dropped.append(dict(**row, removed=id, **one(subset)))
                dropped.append(dict(**row, removed="all earlier", **one(t[~seen])))
    whole = pd.DataFrame(estimates)
    checks = pd.DataFrame(dropped)
    if len(whole) != 108:
        raise ValueError("Unexpected trial coverage")
    primary = whole[whole.term.isin([v[0] for v in prep.LABELS.values()])].copy()
    primary["project"] = primary.term.map({v[0]: k for k, v in prep.LABELS.items()})
    primary["holm"] = 1.0
    for unit, n in [("drug", 45), ("group", 9)]:
        mask = primary.unit.eq(unit)
        if mask.sum() != n:
            raise ValueError("Adjustment universe changed")
        primary.loc[mask, "holm"] = holm(primary.p[mask])
    return whole, checks, primary


def decisions(whole, checks, primary):
    out = []
    for r in primary.loc[primary.project == D].itertuples():
        u = whole[
            (whole.term == OTHER) & whole.unit.eq(r.unit) & whole.name.eq(r.name)
        ].iloc[0]
        f = checks[
            (checks.term == PRIMARY) & checks.unit.eq(r.unit) & checks.name.eq(r.name)
        ]
        if len(f) != r.listed + 1:
            raise ValueError("Incomplete deletion checks")
        other = (
            "absent"
            if not u.informative
            else (
                "higher" if u.direction > 0 else "lower" if u.direction < 0 else "same"
            )
        )
        leave = f[f.removed.ne("all earlier")]
        unexposed = f.loc[f.removed.eq("all earlier")].iloc[0]
        retain = bool(
            r.grade == PASS
            and r.holm < 0.05
            and leave.direction.eq(-1).all()
            and other != "higher"
        )
        out.append(
            {
                "unit": r.unit,
                "name": r.name,
                "grade": r.grade,
                "holm": r.holm,
                "informative": r.informative,
                "lower": r.favor,
                "higher": r.higher,
                "omissions": len(leave),
                "still_lower": int(leave.direction.eq(-1).sum()),
                "separate": other,
                "previous_removed": unexposed.grade,
                "remains": retain,
            }
        )
    return pd.DataFrame(out)


def details(order, decisions):
    labels = decisions[decisions.unit.eq("drug")].set_index("name").grade
    t = order.assign(outcome=order.drug.map(labels))
    if not t.outcome.isin([PASS, FAIL, UNKNOWN]).all():
        raise ValueError("Missing adjudication")
    return t


def comparison(t):
    main = {**rank.MAIN, "airway": "generated"}
    rows = []
    for panel, f in t.groupby("panel"):
        if (
            f.duplicated(["drug", "method"]).any()
            or (f.groupby("method").picked.sum() != rank.K).any()
        ):
            raise ValueError("Different budget")
        base = f.loc[f.method.eq(main[panel]) & f.picked]
        a = set(base.parent)
        b = set(base.parent[base.outcome.eq(UNKNOWN)])
        tie = bool(base.worst.gt(rank.K).any())
        for name, g in f.groupby("method"):
            k = g[g.picked]
            known = int(k.outcome.eq(PASS).sum())
            spread = set(k.parent[k.outcome == UNKNOWN])
            diff = int(base.outcome.eq(PASS).sum()) - known
            lo = diff - len(spread - a)
            hi = diff + len(b - set(k.parent))
            core = g[g.worst.le(rank.K)]
            boundary = g[g.best.le(rank.K) & g.worst.gt(rank.K)]
            fixed = int(core.outcome.eq(PASS).sum())
            passing = int(boundary.outcome.eq(PASS).sum())
            slots = rank.K - len(core)
            rows.append(
                {
                    "panel": panel,
                    "method": name,
                    "title": g.title.iloc[0],
                    "primary": name == main[panel],
                    "confirmed": known,
                    "unknown": len(spread),
                    "failed": len(k) - known - len(spread),
                    "overlap": len(set(k.parent) & a),
                    "gain": diff,
                    "gain_min": lo,
                    "gain_max": hi,
                    "tie": bool(slots),
                    "tie_min": fixed + max(0, slots - (len(boundary) - passing)),
                    "tie_max": fixed + min(slots, passing),
                    "lead": bool(
                        name != main[panel] and not tie and diff >= 2 and lo > 0
                    ),
                }
            )
    result = pd.DataFrame(rows)
    better = result[~result.primary].groupby("panel").lead.all()
    return result.assign(advances=result.panel.map(better) & result.primary)


def receipt():
    files = [
        rank.LOCK,
        data.RECEIPT,
        HERE / "metabolic_eval.py",
        HERE / "metabolic_math.py",
        *[P / n for n in FILES],
    ]
    if D == "copd":
        files.append(P / "airway" / "lock.json")
    for k in list(rank.MAIN) + (["airway"] if D == "copd" else []):
        files.append(rank.folder(k) / "outcomes.csv")
    return {str(p.relative_to(HERE.parents[1])): stamp(p) for p in files}


def run(check):
    counts = data.frozen()
    _, orders, _ = rank.frozen()
    if D == "copd":
        import metabolic_airway as alternate

        orders = pd.concat([orders, alternate.frozen()[-2]], ignore_index=True)
    v = percentages(counts)
    whole, checks, primary = combine(counts)
    d = decisions(whole, checks, primary)
    t = details(orders, d)
    summary = comparison(t)
    for panel, q in t.groupby("panel"):
        answers = (
            q[["parent", "outcome"]]
            .drop_duplicates()
            .sort_values("parent")
            .rename(columns={"parent": "id"})
        )
        if not answers.id.is_unique:
            raise ValueError("Inconsistent outcome")
        publish(rank.folder(panel) / "outcomes.csv", answers, check)
    for f, rows in zip(
        FILES, [v, whole, checks, primary, t[t.picked], summary, d], strict=True
    ):
        publish(P / f, rows, check)
    publish(STORE, receipt(), check)
    print(D, d.to_string(index=False))
    print(summary[summary.primary].to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
