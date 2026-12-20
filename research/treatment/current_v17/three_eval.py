"""Grade fixed lists. A positive here is a laboratory warning, never evidence of benefit."""

import argparse

import numpy as np
import pandas as pd

import family_metrics as fm
import three_fit as fit
from three_base import ALL, STUDY, B, D, L, N, P, save, stamp, table
from three_fit import FULL, method, search
from three_read import ASSAY, FLAG, LABS, RAW, RISK
from three_search import BASE, PG, first

FOLLOW = {
    "survival": N / "current_v17/amyloid_cross/outcomes.csv",
    "both": N / "current_v17/first/observations.csv.gz",
    "drug": L / "second_donor/compounds.csv",
    **{k: r / "wider_tests/outcomes.csv" for k, r in zip(ALL, [L, B, N], strict=True)},
}
BUDGET = 5
CORE = [ASSAY[3], FULL, BASE, search.RANDOM, search.LOCAL]
DELETIONS = [method(k) for k in search.ARMS if k not in ("All", "Shuffled")]


def followup(t, x):
    if not np.array_equal(x.key, t.key):
        raise ValueError("Out of order")

    def join(p, on="key"):
        return (
            table(p)
            .set_index(on, verify_integrity=True)
            .reindex(t[on].to_numpy())
            .reset_index(drop=True)
        )

    a = join(RAW["air"], "entry")
    u = join(FOLLOW["drug"])
    n = join(FOLLOW["both"])
    b = join(RAW["bone"])
    v = join(FOLLOW["survival"])
    if (
        not np.array_equal(u.label, t.entry)
        or not np.array_equal(b.maximum, x.maximum)
        or not np.array_equal(n.viability1, x.viability1)
        or not np.array_equal(n.viability2, x.viability2)
    ):
        raise ValueError("Wrong parent")
    y = x.assign(
        strict=t.strict,
        previous_three=t.previous_three,
        small_intersection=t.small_intersection,
        air_listed=u.listed,
        growth=a.both,
        repurchase=a.repurchase_increased_growth,
        area=a.increased_bronchosphere_area,
        formation=a.increased_colony_formation,
        air_both=a.both_low,
        bone_strong=b.severe,
        bone_disagree=b.disagree,
        bone_all=b.all_warn,
        bone_duplicates=x.n.gt(1),
        tau1=n.tau1,
        tau2=n.tau2,
        tau_pass=n.both,
        neuron_both=x[["viability1", "viability2"]].max(1).lt(-1),
        survival=v.survival,
        amyloid_pass=v.joint,
        amyloid_repeat=v.repeated,
    )
    y["low_survival"] = y.survival.lt(0.9).where(y.survival.notna())
    y["tau_check"] = n.confirmation_repeat_positive
    y["nerve_damage"] = n.damage
    for label in n.columns:
        if label.startswith("confirm_"):
            y[label] = n[label]
    if not (
        y.growth.eq(y[["donor1", "donor2a"]].min(1).gt(1.96)).all()
        and y.air_both.eq(y[["donor1", "donor2a"]].max(1).lt(-1.96)).all()
        and y.bone_strong.eq(y.maximum.gt(50)).all()
        and y.bone_disagree.eq(y.maximum.gt(30) & y.minimum.le(30)).all()
        and y.tau_pass.eq(y[["tau1", "tau2"]].max(1).lt(-2) & ~y.neuron_flag).all()
    ):
        raise ValueError("Changed follow-up definition")
    for tag in ALL:
        q = join(FOLLOW[tag])
        for k in [
            "listed",
            "status",
            "free_peak_min_uM",
            "free_peak_max_uM",
            "screen_um",
            "exposure",
        ]:
            y[tag + "_earlier_" + k] = q[k]
    y["hit"] = y[FLAG[STUDY]]
    y["level"] = y[RISK[STUDY]]
    y["warnings"] = y[list(FLAG.values())].sum(1)
    y["other_warnings"] = y.warnings - y.hit.astype(int)
    y["isolated"] = y.hit & y.other_warnings.eq(0)
    return y


def lab_coverage(a):
    """RNA and image are flags. Counts are continuous ratios, with missing reads."""
    return {k: int(a[k].sum() if k in ("image", "rna") else a[k].count()) for k in LABS}


def subsets(x):
    large = x.family.value_counts().idxmax()
    yield from [
        ("Full", x.key.notna()),
        ("Strict", x.strict),
        ("Earlier", x.previous_three),
        ("Older matches", x.small_intersection),
        ("Added", ~x.previous_three),
        ("Smaller families", x.family.ne(large)),
    ]


def count_families(x, ix):
    v = x.iloc[ix]
    h = v[v.hit]
    return {
        "hit_families": h.family.nunique(),
        "selected_families": v.family.nunique(),
        "biggest_share": v.family.value_counts().max(),
        "isolated": int(h.isolated.sum()),
        "all_three": int(h.warnings.eq(3).sum()),
    }


def evaluate(x, z, choice, part, fraction, n=10000):
    labels = fit.rules(z)
    orig = part == "Full"
    if not np.array_equal(z.key, x.key) or not np.array_equal(z.fold, x.fold):
        raise ValueError("Different test set")
    scores = z[labels].to_numpy(float)
    truth = x.hit.to_numpy(bool)
    groups, a, index, stats = fm.fixed(x, scores, x.level.to_numpy(), truth, labels)
    if orig:
        fm.check_selected(x, labels, index, choice)
    j = labels.index(PG)
    stats2 = pd.DataFrame([count_families(x, h) for h in index.T])
    if orig and fraction == 1:
        interval = fm.uncertainty(x, truth, stats, j, "family", True, n, 20261220)
    else:
        interval = pd.DataFrame()
    summary = pd.concat([a, stats2, interval], axis=1)
    summary["unknown"] = 0
    summary["missed"] = summary.positives - summary.hits
    summary["clear_selected"] = summary.budget - summary.hits
    summary["overlap"] = [len(set(h) & set(index[:, j])) for h in index.T]
    summary["additional"] = a.hits.iloc[j] - a.hits
    summary["extra_families"] = stats2.hit_families.iloc[j] - stats2.hit_families
    # Count ties that actually straddle the cutoff.
    spans = []
    for k, r in stats[0]:
        top = scores[r[BUDGET - 1], np.arange(len(labels))]
        t = scores[r, np.arange(len(labels))] == top
        spans.append(
            pd.DataFrame(
                {
                    "fold": k,
                    "rule": labels,
                    "tied": t.sum(0),
                    "places": t[:BUDGET].sum(0),
                    "spanning": t[BUDGET:].any(0),
                }
            )
        )
    groups = groups.merge(pd.concat(spans), on=["fold", "rule"], validate="1:1")
    summary["groups_tied"] = (
        groups.groupby("rule").spanning.sum().reindex(labels).to_numpy()
    )
    meta = {"subset": part, "fraction": fraction}
    return summary.assign(**meta), groups.assign(**meta)


def decide(summary):
    a = summary[summary.subset.eq("Full") & summary.fraction.eq(1)].set_index("rule")
    q = a.loc[CORE + DELETIONS].reset_index()
    q["met"] = (
        (q.additional >= 2)
        & (q.hits_gain_low > 0)
        & (q.extra_families >= 0)
        & q.unknown.eq(0)
    )
    main = bool(q[q.rule.isin(CORE)].met.all())
    return {
        "advance": main,
        "compared_to": CORE,
        "deletions": {
            k: bool(p) for k, p in zip(q.rule, q.met, strict=True) if k in DELETIONS
        },
        "particle_hits": int(a.at[PG, "hits"]),
        "order": float(a.at[PG, "correct"]),
    }, q


def cross(x):
    rows = []
    for part, index in subsets(x):
        a = x[index]
        for target in ALL:
            h = a[FLAG[target]]
            others = a[list(FLAG.values())].sum(1) - h.astype(int)
            for n in range(3):
                s = others.eq(n)
                rows.append(
                    {
                        "subset": part,
                        "tissue": target,
                        "others": n,
                        "n": int(s.sum()),
                        "hits": int((h & s).sum()),
                        "families": a.family[s].nunique(),
                        "hit_families": a.family[s & h].nunique(),
                    }
                )
    return pd.DataFrame(rows)


def run(check):
    t, data, z, q = fit.frozen()
    x = followup(t, data)
    picked = q.drop(columns="fold").merge(x, on="key", validate="m:1")
    if len(picked) != len(q):
        raise ValueError("Unmatched choices")
    results = []
    coverage = []
    for label, keep in subsets(x):
        a = x[keep].reset_index(drop=True)
        sizes = a.fold.value_counts().reindex(range(4), fill_value=0)
        possible = bool(
            sizes.min() >= BUDGET and len(fm.indices(a, a.hit.to_numpy(bool))[0])
        )
        coverage.append(
            dict(
                subset=label,
                n=len(a),
                families=a.family.nunique(),
                hits=int(a.hit.sum()),
                unknown=int(a.hit.isna().sum()),
                possible=possible,
                **lab_coverage(a),
                **{"group" + str(k): int(v) for k, v in sizes.items()},
            )
        )
        if not possible:
            continue
        for f in fit.FRAC if label == "Full" else [1.0]:
            s = z[z.fraction.eq(f) & z.key.isin(a.key)].reset_index(drop=True)
            results.append(evaluate(a, s, q[q.fraction.eq(f)], label, f))
    summary, groups = [
        pd.concat(r, ignore_index=True) for r in zip(*results, strict=True)
    ]
    decision, tests = decide(summary)
    decision["inputs"] = {
        **{k: stamp(p) for k, p in FOLLOW.items()},
        "lock": stamp(P / "lock.json"),
    }
    y = pd.DataFrame(
        {"id": first.identifier(t), "outcome": np.where(x.hit, "pass", "fail")}
    )
    for name, val in [
        ("observations.csv.gz", x),
        ("picked.csv.gz", picked),
        ("groups.csv.gz", groups),
        ("subsets.csv", pd.DataFrame(coverage)),
        ("results.csv.gz", summary),
        ("tests.csv", tests),
        ("decision.json", decision),
        ("overlap.csv", cross(x)),
        (fit.ROUND / "outcomes.csv", y),
    ]:
        save(name, val, check)
    print(D, decision["advance"], decision["particle_hits"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
