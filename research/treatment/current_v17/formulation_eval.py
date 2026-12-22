"""Read known outcomes only after saving a complete ordering and all pressure pairs."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import formulation_rank as l
require_local(l, l.i, l.i.u)
P, HERE, D, read, publish, stamp = l.P, l.HERE, l.D, l.read, l.publish, l.stamp
OUT = ("curve", "switches", "summary", "agreement", "drop_family", "comparisons")
KEY = ["arm", "method"]
MAIN = "balanced"
LOCK = P / "evidence.json"


def distances(x):
    s = l.i.u
    expected = {(s.TISSUE, s.fit.N)}
    if D == "osteo":
        expected.add(("breakdown", 3))
    counts = set(x.groupby("tissue").fold.nunique().items())
    if (
        counts != expected
        or x.duplicated(["tissue", "fold", "step", "arm", "seed"]).any()
    ):
        raise ValueError("Incomplete donor groups")
    grid = {
        ("measured", 0, "both"),
        *itertools.product((s.OLD, s.NEW), s.STEPS, ("both", *map(str, s.SEEDS))),
    }
    for (t, f), g in x.groupby(["tissue", "fold"]):
        if (
            set(zip(g.arm, g.step, g.seed.astype(str), strict=True)) != grid
            or not (g.distance >= 0).all()
            or not np.isfinite(g.distance).all()
        ):
            raise ValueError("Changed steps")
    for t, g in x.groupby("tissue"):
        ref = g[g.arm == "measured"].set_index("fold", verify_integrity=True).distance
        for (arm, step, seed), p in g.groupby(["arm", "step", "seed"]):
            d = p.set_index("fold").distance.reindex(ref.index)
            if d.isna().any():
                raise ValueError("Different folds")
            yield {
                "tissue": t,
                "arm": arm,
                "step": step,
                "seed": seed,
                "groups": len(d),
                "average": float(d.mean()),
                "better": int((d < ref - l.EPS).sum()),
                "worse": int((d > ref + l.EPS).sum()),
                "min_gap": float((d - ref).min()),
                "max_gap": float((d - ref).max()),
            }


def switches(v):
    pairs = list(itertools.combinations(l.i.SIX, 2))
    lead = tuple(sorted(l.PRIOR))
    for method, g in v.groupby("method"):
        d = g.pivot(index=["first", "second"], columns="arm", values="pick")
        if (
            list(d.index) != pairs
            or set(d) != set(l.ARMS) | set(l.REF)
            or d.isna().any().any()
        ):
            raise ValueError("Different survey pairs")
        for arm in d:
            if not all(a in (*k, "tie") for k, a in d[arm].items()):
                raise ValueError("Invalid decision")
            yield {
                "method": method,
                "arm": arm,
                "prior": d.at[lead, "old"],
                "current": d.at[lead, arm],
                "changed_from_old": int((d[arm] != d.old).sum()),
                "changed_from_direct": int((d[arm] != d.direct).sum()),
                "ties": int(d[arm].eq("tie").sum()),
            }


def covered(df, ranks):
    if df.duplicated(["read", "parent"]).any() or set(df["read"]) != {
        "updated",
        "original",
    }:
        raise ValueError("Repeated drug or changed evidence")
    g = ranks[ranks.arm == "old"]
    ref = g[g.method == MAIN]
    named = ["parent", "family", "trial"]

    def roster(z):
        return set(z[named].itertuples(name=None, index=False))

    ref_ids = roster(ref)
    if len(ref_ids) != l.i.f.PANELS[D][0] or not ref.parent.is_unique:
        raise ValueError("Panel size")
    if any(roster(q) != ref_ids for _, q in df.groupby("read")):
        raise ValueError("Different trial sample")
    if (
        not df[["hit", "miss", "unknown"]].sum(axis=1).eq(1).all()
        or not df[["hit", "miss", "unknown", "any_flag", "two_trials"]]
        .isin([0, 1])
        .all()
        .all()
    ):
        raise ValueError("Incompatible outcome indicators")
    for col, state in [("hit", "pass"), ("miss", "fail"), ("unknown", "unknown")]:
        if not df[col].eq(1).equals(df.outcome.eq(state)):
            raise ValueError("Bad reading")
    for _, g in ranks.groupby(KEY):
        if (
            roster(g) != ref_ids
            or list(g["rank"]) != list(range(1, len(ref) + 1))
            or not g.selected.equals(g["rank"] <= l.K)
            or not g.score.is_monotonic_decreasing
        ):
            raise ValueError("Ranks differ")
    return ranks.merge(df.drop(columns="drug"), on=named, how="left", validate="m:m")


def ordered_pairs(g):
    # Pair a favorable with an unfavorable result. Unknowns have no sign.
    # Count ties as one half. Keep within-family comparisons separate.
    for a, b in itertools.product(
        g.loc[g.hit == 1].itertuples(), g.loc[g.miss == 1].itertuples()
    ):
        diff = a.score - b.score
        yield (a.family, b.family, 0.5 if abs(diff) <= l.EPS else float(diff > 0))


def concord(pairs, within, excluded=""):
    vals = [v for a, b, v in pairs if (a == b) == within and excluded not in (a, b)]
    return {
        "n": len(vals),
        "right": int(vals.count(1)),
        "wrong": int(vals.count(0)),
        "ties": int(vals.count(0.5)),
        "fraction": sum(vals) / len(vals) if vals else "",
    }


def evaluate(data):
    summaries = []
    across = []
    drop = []
    for (reading, arm, method), g in data.groupby(["read", *KEY]):
        if not g.parent.is_unique:
            raise ValueError("Do not double count drugs")
        q = g.loc[g.selected].sort_values("rank")
        if len(q) != l.K:
            raise ValueError("Different budget")
        key = {"read": reading, "arm": arm, "method": method}
        focus = g.set_index("parent").loc[l.FOCUS]
        summaries.append(
            dict(
                **key,
                selected="|".join(q.drug),
                hit=q.hit.sum(),
                miss=q.miss.sum(),
                unknown=q.unknown.sum(),
                large=q.large.sum(),
                flagged=q.any_flag.sum(),
                two_trials=q.two_trials.sum(),
                any_trial_flagged=(q.trials_flagged > 0).sum(),
                focus_rank=int(focus["rank"]),
                focus_selected=bool(focus.selected),
            )
        )
        pairs = list(ordered_pairs(g))
        for within in (False, True):
            across.append(
                dict(
                    **key,
                    comparison="within" if within else "across",
                    **concord(pairs, within),
                )
            )
        for excluded in sorted(g.family.unique()):
            drop.append(
                dict(**key, omitted=excluded, **concord(pairs, False, excluded))
            )
    return map(pd.DataFrame, [summaries, across, drop])


def improved(new, base):
    return (
        new.hit > base.hit
        and new.flagged <= base.flagged
        and new.unknown <= base.unknown
    )


def verdict(summary, agreements, drop):
    for reading, g in summary.groupby("read"):
        s = g.set_index(KEY, verify_integrity=True)
        a = agreements[
            (agreements["read"] == reading) & (agreements.comparison == "across")
        ].set_index(KEY, verify_integrity=True)
        v = drop[drop["read"] == reading].pivot(
            index="omitted", columns=KEY, values="fraction"
        )
        n = ("new", MAIN)
        for base in [
            ("old", MAIN),
            ("direct", MAIN),
            ("projected", MAIN),
            ("size", "enrolled"),
        ]:
            one, two = s.loc[n], s.loc[base]
            both = a.at[n, "n"] > 0 and a.at[base, "n"] == a.at[n, "n"]
            available = v[n].ne("") & v[base].ne("") & v[n].notna() & v[base].notna()
            left = v.loc[available, n].astype(float)
            right = v.loc[available, base].astype(float)
            ahead = int((left > right + l.EPS).sum())
            clean = improved(one, two)
            beats = bool(
                both
                and a.at[n, "fraction"] > a.at[base, "fraction"] + l.EPS
                and ahead == len(v)
            )
            yield {
                "read": reading,
                "control": base[0],
                "better_count": bool(clean),
                "leaves": len(v),
                "unavailable": int((~available).sum()),
                "ahead": ahead,
                "better_order": beats,
                "passed": bool(clean and beats),
            }


def grade(ranks, choices, evidence, held):
    data = covered(evidence, ranks)
    summary, pairs, drop = evaluate(data)
    results = pd.DataFrame(verdict(summary, pairs, drop))
    decision = {
        reading: bool(len(g) == 4 and g.passed.all())
        for reading, g in results.groupby("read")
    }
    decision["both_readings"] = all(decision.values())
    return {
        "curve": pd.DataFrame(distances(held)),
        "switches": pd.DataFrame(switches(choices)),
        "summary": summary,
        "agreement": pairs,
        "drop_family": drop,
        "comparisons": results,
    }, decision


def run(check):
    x = l.frozen()
    tables, decision = grade(
        x["ranks"],
        x["choices"],
        read(HERE / "preferences/parents.csv"),
        read(P / "held.csv"),
    )
    for k in OUT:
        publish(P / (k + ".csv"), tables[k], check)
    files = [
        Path(__file__),
        l.LOCK,
        HERE / "preferences/parents.csv",
        P / "held.csv",
        *(P / (k + ".csv") for k in OUT),
    ]
    publish(
        LOCK,
        {
            "disease": D,
            "pass_both": decision,
            "files": {str(p.relative_to(HERE)): stamp(p) for p in files},
        },
        check,
    )
    print(D, decision)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
