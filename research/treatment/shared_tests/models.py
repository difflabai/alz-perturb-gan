"""Paired comparisons on a common pool with chemical families kept together."""

from collections import Counter

import numpy as np

from eligibility import BUDGET, MAIN, PG, QUESTIONS, checkarg, lock, ordered, rows, save


def bounds(left, right, known):
    a, b = set(left), set(right)

    def side(s):
        return sum(known[k] for k in s if k in known), len(s - known.keys())

    hitA, p = side(a - b)
    hitB, q = side(b - a)
    return hitA - hitB - q, hitA - hitB + p


def permutation(a, b, known, fam):
    contributions = Counter()
    for k in set(a) - set(b):
        contributions[fam[k]] += known[k]
    for k in set(b) - set(a):
        contributions[fam[k]] -= known[k]
    vals = [v for v in contributions.values() if v]
    hist = Counter({0: 1})
    for v in vals:
        added = Counter()
        for n, c in hist.items():
            added[n - v] += c
            added[n + v] += c
        hist = added
    test = abs(sum(vals))
    return len(vals), sum(v for k, v in hist.items() if abs(k) >= test) / sum(
        hist.values()
    )


def holm(raw):
    # Step-down familywise correction over all registered paired tests.
    n = len(raw)
    result = [None] * n
    worst = 0
    for r, i in enumerate(sorted(range(n), key=raw.__getitem__)):
        worst = max(worst, min(1.0, (n - r) * raw[i]))
        result[i] = worst
    return result


def first_ten(counts, labels, k=BUDGET):
    # Rows are multiplicities of a ranked list, drawn by family.
    # The crossing drug may fill fewer than all copies in the final places.
    if (counts < 0).any() or np.min(counts.sum(axis=1)) < k:
        raise ValueError("bad sample")
    slots = np.minimum(k, counts.cumsum(axis=1, dtype=np.int32))
    return np.diff(slots, axis=1, prepend=0) @ labels


def bootstrap(ranks, picks, measured, fam, size=5000):
    families = sorted(set(fam.values()))
    codes = {k: i for i, k in enumerate(families)}
    eligible = sorted(measured)
    if len(families) < BUDGET:
        raise ValueError("too few clusters")
    n = len(codes)
    rng = np.random.default_rng(20261216)
    count = rng.multinomial(n, np.full(n, 1 / n), size=size).astype(np.int16)
    if count.shape != (size, n) or not (count.sum(axis=1) == n).all():
        raise ValueError("draws")
    result = {}
    for m, keys in picks.items():
        order = ordered(ranks, m, eligible)
        if keys != order[:BUDGET]:
            raise ValueError(m)
        col = [codes[fam[k]] for k in order]
        labels = np.array([measured[k] for k in order])
        chunks = np.array_split(count, 10)
        result[m] = np.concatenate([first_ten(f[:, col], labels) for f in chunks])
    return result


def times(ranks, picks, tests):
    fam = {k: r["family"] for k, r in tests.items()}
    labels = {k: int(r["pass"]) for k, r in tests.items()}
    draws = bootstrap(ranks, picks, labels, fam)
    result = []
    for a in PG:
        for b in picks:
            if a == b:
                continue
            delta = sum(labels[k] for k in picks[a]) - sum(labels[k] for k in picks[b])
            count, p = permutation(picks[a], picks[b], labels, fam)
            l, h = np.quantile(
                draws[a] - draws[b], [0.025, 0.975], method="inverted_cdf"
            )
            result.append(
                {
                    "reference": a,
                    "comparison": b,
                    "shared": len(set(picks[a]) & set(picks[b])),
                    "difference": delta,
                    "lower95": int(l),
                    "upper95": int(h),
                    "informative_families": count,
                    "swap_p": p,
                }
            )
    for r, v in zip(result, holm([r["swap_p"] for r in result]), strict=True):
        r["holm_p"] = v
        r["required_baseline"] = int(not r["comparison"].startswith("ParticleGAN"))
        r["cleared"] = int(r["difference"] >= 2 and r["lower95"] > 0 and v < 0.05)
    if sum(r["required_baseline"] for r in result) != 54:
        raise ValueError("baselines")
    return result


def compare(check):
    ranks, _wider, original, pools, lists = lock(True)
    tables = rows("shared_tests/tests.csv")
    outcomes = {q: {r["key"]: r for r in tables if r["scope"] == q} for q in QUESTIONS}
    if sum(map(len, outcomes.values())) != len(tables) or any(
        pools[q].keys() != outcomes[q].keys() for q in QUESTIONS
    ):
        raise ValueError("pool")
    out = []
    for q in QUESTIONS:
        lab = outcomes[q]
        for m, ks in lists[q].items():
            selected = [lab[k] for k in ks]
            if any(r["pass"] not in ("0", "1") for r in selected):
                raise ValueError("unmeasured")
            y = [r for r in selected if int(r["pass"])]
            o = {
                "scope": q,
                "method": m,
                "eligible": len(lab),
                "budget": len(ks),
                "families": len({r["family"] for r in selected}),
                "overlap_with_original": len(set(ks) & set(original[m])),
                "shared_first": len(set(ks) & set(lists[q][PG[0]])),
                "shared_repeat": len(set(ks) & set(lists[q][PG[1]])),
            }
            for col in (
                "first",
                "other",
                "pass",
                "pg_pass",
                "strict",
                "adjusted_strict",
                "mean",
            ):
                o[col] = sum(r[col] == "1" for r in selected)
                if any(r[col] == "" for r in lab.values()) or col in (
                    "other",
                    "strict",
                    "adjusted_strict",
                ):
                    o[col + "_unknown"] = sum(r[col] == "" for r in selected)
            o.update(
                {
                    "warning_all": sum(r["growth"] == "warning" for r in selected),
                    "warning_hits": sum(r["growth"] == "warning" for r in y),
                    "clear_hits": sum(r["growth"] == "clear" for r in y),
                    "in_range_hits": sum(r["fits_min"] == "1" for r in y),
                    "clear_and_in_range": sum(
                        r["fits_min"] == "1" and r["growth"] == "clear" for r in y
                    ),
                    "signals": "|".join(r["name"] for r in y),
                }
            )
            out.append(o)
    save("methods.csv", out, check)
    known = {k: int(r["pass"]) for k, r in outcomes[MAIN].items()}
    old = []
    for m, ks in original.items():
        hits = sum(known[k] for k in ks if k in known)
        absent = [ranks[k]["name"] for k in ks if k not in known]
        result = {
            "method": m,
            "pass": hits,
            "fail": BUDGET - hits - len(absent),
            "unknown": len(absent),
            "missing": "|".join(absent),
        }
        for tag, ref in zip(("first", "repeat"), PG):
            lo, hi = bounds(original[ref], ks, known)
            result.update({tag + "_minus_low": lo, tag + "_minus_high": hi})
        old.append(result)
    save("original.csv", old, check)
    pairs = times(ranks, lists[MAIN], outcomes[MAIN])
    save("differences.csv", pairs, check)
    leaders = Counter({r["method"]: r["pass"] for r in out if r["scope"] == MAIN})
    print(
        "Primary",
        [leaders[m] for m in PG],
        "best observed",
        leaders.most_common(1),
        "criteria",
        sum(r["cleared"] for r in pairs),
    )
    return out, pairs


if __name__ == "__main__":
    compare(checkarg())
