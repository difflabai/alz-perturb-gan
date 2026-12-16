"""Compare archived predictions fairly within a single test and set of materials."""

import json
from itertools import combinations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

# isort: off
from evaluate import YES, NO
from match import BASE, TESTS, e, path
from models import bounds, permutation, holm
import functools
import operator

# isort: on
MEASURED = {
    "ParticleGAN": "Measured substitute",
    "ParticleGAN repeat": "Measured substitute repeat",
}


def labels(t, field):
    return {k: int(v[field] == YES) for k, v in t.items() if v[field] in (YES, NO)}


def summary(ks, values):
    passed = sum(values.get(k, 0) for k in ks)
    missing = sum(k not in values for k in ks)
    return {
        "hits": passed,
        "misses": len(ks) - passed - missing,
        "unknown": missing,
        "upper": passed + missing,
    }


def directions(x, positive, negative):
    if not len(positive) or not len(negative):
        return np.array([])
    return (
        np.array([x[k] for k in positive])[:, None]
        - np.array([x[k] for k in negative])[None, :]
    )


def pairs(x, y, z):
    a = np.sign(x).reshape(len(z[0]), len(z[1]))
    b = np.sign(y).reshape(len(z[0]), len(z[1]))
    diff = a != b
    pos = np.nonzero(diff)[0]
    neg = np.nonzero(diff)[1]
    members = {z[0][i] for i in pos} | {z[1][i] for i in neg}
    return {
        "compared": int(a.size),
        "changed": int(diff.sum()),
        "different_medicines": len(members),
        "first_only": int(((a > 0) & (b < 0)).sum()),
        "second_only": int(((a < 0) & (b > 0)).sum()),
        "first_tied": int(((a == 0) & (b != 0)).sum()),
        "second_tied": int(((a != 0) & (b == 0)).sum()),
        "both_right": int(((a > 0) & (b > 0)).sum()),
        "both_wrong": int(((a < 0) & (b < 0)).sum()),
        "both_tied": int(((a == 0) & (b == 0)).sum()),
    }


def resample(z, delta, groups):
    if not delta.size:
        return ("", "", 0)
    levels = sorted({groups[k] for k in functools.reduce(operator.iadd, z, [])})
    code = {u: i for i, u in enumerate(levels)}
    g = [[code[groups[k]] for k in vs] for vs in z]
    counts = np.random.default_rng(20261216).multinomial(
        len(levels), np.full(len(levels), 1 / len(levels)), size=3000
    )
    a, b = [counts[:, v] for v in g]
    den = a.sum(axis=1) * b.sum(axis=1)
    good = den > 0
    num = ((a @ delta) * b).sum(axis=1)
    dr = num[good] / den[good]
    if not len(dr):
        return ("", "", 0)
    return (
        *[float(x) for x in np.quantile(dr, [0.025, 0.975], method="inverted_cdf")],
        len(dr),
    )


def track(check):
    ranks, fams, original = e.inputs()
    groups = {k: fams[k]["family"] for k in ranks}
    picks = json.loads((BASE / "picks.json").read_text())
    records = e.rows(BASE / "results.csv")
    methods = []
    comparisons = []
    benchmarks = []
    differences = []
    every = []
    for panel in TESTS:
        for pop, selected in picks[panel].items():
            sub = e.index(
                r
                for r in records
                if r["panel"] == panel and r["pool"] == pop and r["ranked"] == "1"
            )
            if selected != (e.pick(ranks, original, sub) if len(sub) >= 20 else {}):
                raise ValueError(panel)
            if pop == "exact" and selected != json.loads(
                (path(panel) / "picks.json").read_text()
            ):
                raise ValueError("different picks")
            rules = ["outcome"] + (["lab_calls"] if panel in ("airway", "bone") else [])
            for field in rules:
                known = labels(sub, field)
                context = {"panel": panel, "pool": pop, "rule": field}
                pos = sorted(k for k, y in known.items() if y == 1)
                neg = sorted(k for k, y in known.items() if y == 0)
                z = [pos, neg]
                scores = {}
                selected_union = set().union(*selected.values())
                n, opened = len(sub), len(sub) - len(known)
                bench = dict(
                    **context,
                    ranked=n,
                    families=len({groups[k] for k in sub}),
                    passes=len(pos),
                    failures=len(neg),
                    unknown=opened,
                    uniform_low=10 * len(pos) / n,
                    uniform_high=10 * (len(pos) + opened) / n,
                    distinct_picks=len(selected_union),
                    any_hit=len(selected_union & set(pos)),
                    distinct_lists=len({frozenset(ks) for ks in selected.values()}),
                )
                benchmarks.append(bench)
                for m in original:
                    ids = selected.get(m, [])
                    ranked = e.ordered(ranks, m, sub)
                    score = {k: e.number(ranks[k][m]) for k in sub}
                    a = [known[k] for k in sorted(known)]
                    b = [score[k] for k in sorted(known)]
                    scores[m] = directions(score, pos, neg)
                    roc = ap = ""
                    if pos and neg:
                        roc = float(roc_auc_score(a, b))
                        ap = float(average_precision_score(a, b))
                        if abs(roc - (1 + np.sign(scores[m]).mean()) / 2) > 1e-10:
                            raise ValueError("tie counts")
                    for cohort, choices in [
                        ("original", original[m]),
                        ("same test", ids),
                    ]:
                        if not choices:
                            continue
                        methods.append(
                            dict(
                                **context,
                                cohort=cohort,
                                method=m,
                                **summary(choices, known),
                                covered=len(set(choices) & set(sub)),
                                families=len({groups[k] for k in choices}),
                                hits_by_name="|".join(
                                    ranks[k]["name"]
                                    for k in choices
                                    if known.get(k) == 1
                                ),
                                average_precision=ap if cohort == "same test" else "",
                                roc_auc=roc if cohort == "same test" else "",
                                hit_ranks="|".join(
                                    str(i + 1) for i, k in enumerate(ranked) if k in pos
                                )
                                if cohort == "same test"
                                else "",
                            )
                        )
                for cohort, lists in [("original", original), ("same test", selected)]:
                    for a, b in combinations(lists, 2):
                        l, r = set(lists[a]), set(lists[b])
                        low, high = bounds(l, r, known)
                        every.append(
                            dict(
                                **context,
                                cohort=cohort,
                                first=a,
                                second=b,
                                shared=len(l & r),
                                min_first_extra=low,
                                max_first_extra=high,
                                settled=int(low == high),
                                decided=int(low > 0 or high < 0),
                            )
                        )
                    for run in e.PG:
                        if run not in lists:
                            continue
                        for m in lists:
                            if m == run:
                                continue
                            l, r = set(lists[run]), set(lists[m])
                            low, high = bounds(l, r, known)
                            count, p = permutation(
                                l & known.keys(), r & known.keys(), known, groups
                            )
                            comparisons.append(
                                dict(
                                    **context,
                                    cohort=cohort,
                                    reference=run,
                                    comparison=m,
                                    control=int(not m.startswith("ParticleGAN")),
                                    measured=int(m == MEASURED[run]),
                                    shared=len(l & r),
                                    attainable=10 - len(l & r),
                                    min_extra=low,
                                    max_extra=high,
                                    informative_families=count,
                                    observed_swap_p=p,
                                )
                            )
                            if cohort == "same test" and m in (
                                "Fingerprint",
                                MEASURED[run],
                            ):
                                info = pairs(scores[run], scores[m], z)
                                left, right, valid = resample(
                                    z,
                                    (np.sign(scores[run]) - np.sign(scores[m])) / 2,
                                    groups,
                                )
                                differences.append(
                                    dict(
                                        **context,
                                        reference=run,
                                        comparison=m,
                                        **info,
                                        auc_gain_low=left,
                                        auc_gain_high=right,
                                        usable_draws=valid,
                                    )
                                )
    for r, p in zip(
        comparisons, holm([r["observed_swap_p"] for r in comparisons]), strict=True
    ):
        r["holm"] = p
    for r in benchmarks:
        subset = [
            v
            for v in methods
            if v["panel"] == r["panel"]
            and v["rule"] == r["rule"]
            and v["pool"] == r["pool"]
            and v["cohort"] == "same test"
        ]
        lookup = e.index(subset, ("method",))
        controls = [v for v in subset if not v["method"].startswith("ParticleGAN")]
        if len(controls) != 27:
            raise ValueError("expected 27 controls")
        r["first"] = lookup[e.PG[0]]["hits"]
        r["repeat"] = lookup[e.PG[1]]["hits"]
        r["best"] = max(v["hits"] for v in controls)
        r["best_count"] = sum(v["hits"] == r["best"] for v in controls)
        r["best_names"] = "|".join(
            v["method"] for v in controls if v["hits"] == r["best"]
        )
        blocks = [
            b
            for b in every
            if b["panel"] == r["panel"]
            and b["pool"] == r["pool"]
            and b["rule"] == r["rule"]
            and b["cohort"] == "same test"
        ]
        r["settled"] = sum(b["settled"] for b in blocks)
        r["decided"] = sum(b["decided"] for b in blocks)
        r["tied"] = r["settled"] - sum(b["decided"] and b["settled"] for b in blocks)
    for filename, data in [
        ("methods", methods),
        ("compared", comparisons),
        ("rank_pairs", differences),
        ("benchmarks", benchmarks),
        ("all_pairs", every),
    ]:
        e.save(BASE / (filename + ".csv"), data, check)
    return benchmarks


if __name__ == "__main__":
    track(e.checkarg())
