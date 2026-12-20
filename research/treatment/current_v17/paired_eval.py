"""Evaluate locked paired predictions against lab endpoints. Never pool assays."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

import paired_fit as a
import warning_eval as prior
from paired_fit import MAIN, ROOT, m, pg, s

B = 10000


def bootstrap(groups, family, left, right, values, draws=B):
    """Each family is resampled within its own held group, with all of its compounds."""
    labels, idx = np.unique(family, return_inverse=True)
    if (groups[left] != groups[right]).any() or (idx[left] == idx[right]).any():
        raise ValueError("Pairing mismatch")
    codes, back, n = np.unique(
        idx[left] * len(labels) + idx[right], return_inverse=True, return_counts=True
    )
    row, col = np.divmod(codes, len(labels))
    totals = np.column_stack([np.bincount(back, weights=q) for q in values.T])
    freq = np.zeros((draws, len(labels)), dtype=np.int32)
    rng = np.random.default_rng(m.SEED)
    for k in sorted(set(groups)):
        take = np.unique(idx[groups == k])
        if freq[:, take].any():
            raise ValueError("Family reappears")
        freq[:, take] = rng.multinomial(
            len(take), np.full(len(take), 1 / len(take)), size=draws
        )
    output = []
    for i in range(0, draws, 96):
        z = freq[i : i + 96]
        u = (z[:, row] * z[:, col]).astype(float)
        divisor = u @ n
        valid = divisor > 0
        output.append((u[valid] @ totals) / divisor[valid, None])
    return np.vstack(output)


def align(t, frame):
    if not frame.key.is_unique or set(t.key) != set(frame.key):
        raise ValueError("Different test drugs")
    v = frame.set_index("key", verify_integrity=True).loc[t.key].reset_index()
    np.testing.assert_array_equal(v.fold, t.fold)
    return v


def one(t, scores, choices, fraction, draws=B):
    keys = a.rules(scores)
    x = align(t, scores)[keys].to_numpy()
    group = t.fold.to_numpy()
    family = t.family.to_numpy()
    y = t.hit.astype(int).to_numpy()
    if not np.isfinite(x).all():
        raise ValueError("Unscored rows")
    sel = prior.top(t, x, a.UNIT)
    found = y @ sel
    i, j, credit, acc, balanced, small = prior.rates(group, family, y, x)
    n_m = keys.index(MAIN)
    chosen = choices.groupby("rule").key.agg(set)
    for k, v in zip(keys, sel.T, strict=True):
        if set(t.key[v]) != chosen[k]:
            raise ValueError("Selection changed")
    chance = np.array([1.0])
    detail = []
    for k in range(4):
        mask = group == k
        positives = int(y[mask].sum())
        chance = np.convolve(
            chance,
            hypergeom.pmf(np.arange(a.UNIT + 1), int(mask.sum()), positives, a.UNIT),
        )
        pairs = group[i] == k
        detail.append(
            pd.DataFrame(
                {
                    "rule": keys,
                    "fold": k,
                    "fraction": fraction,
                    "n": mask.sum(),
                    "signals": positives,
                    "hits": y[mask] @ sel[mask],
                    "pairs": pairs.sum(),
                    "correct": credit[pairs].mean(0) if pairs.any() else np.nan,
                }
            )
        )
    table = pd.DataFrame(
        {
            "rule": keys,
            "fraction": fraction,
            "n": len(t),
            "families": len(set(family)),
            "signals": y.sum(),
            "positive_families": len(set(family[y == 1])),
            "pairs": len(i),
            "correct": acc,
            "balanced": balanced,
            "without_largest": small,
            "hits": found,
            "places": a.UNIT * 4,
            "expected": np.arange(len(chance)) @ chance,
            "tail": [chance[k:].sum() for k in found],
            "gain": acc[n_m] - acc,
            "additional": found[n_m] - found,
        }
    )
    if fraction == 1:
        samples = bootstrap(group, family, i, j, credit, draws)
        table["low"], table["high"] = prior.quantiles(samples)
        table["gain_low"], table["gain_high"] = prior.quantiles(
            samples[:, [n_m]] - samples
        )
        table["draws"] = len(samples)
    return table, pd.concat(detail, ignore_index=True)


def accuracy(t, values, vectors, split):
    rows = []
    for (fold, fraction), q in split.groupby(["fold", "fraction"]):
        roles = q.set_index("key", verify_integrity=True).loc[t.key]
        fit = roles.role.eq("fit").to_numpy()
        test = roles.role.eq("test").to_numpy()
        if not np.array_equal(test, t.fold == fold) or set(t.family[fit]) & set(
            t.family[test]
        ):
            raise ValueError("Altered splits")
        a1 = a.rank(values[fit], values[test])
        for name, z in vectors[
            (vectors.fold == fold) & (vectors.fraction == fraction)
        ].groupby("method"):
            predicted = (
                z.set_index("key", verify_integrity=True)
                .loc[t.key[test], ["a", "b"]]
                .to_numpy()
            )
            target = a1
            if name == a.FULL:
                target = a.rank(
                    values[fit | roles.role.eq("guard").to_numpy()], values[test]
                )
            sq = (target - predicted) ** 2
            if not np.isfinite(sq).all() or len(z) != test.sum():
                raise ValueError("Wrong alignment")
            rows.append(
                {
                    "fold": fold,
                    "fraction": fraction,
                    "rule": name,
                    "n": len(z),
                    "squared": float(sq.sum()),
                    "error": float(np.sqrt(sq.mean())),
                    "first": float(np.sqrt(sq[:, 0].mean())),
                    "second": float(np.sqrt(sq[:, 1].mean())),
                }
            )
    table = pd.DataFrame(rows)
    group = table.groupby(["fraction", "rule"])[["n", "squared"]].sum().reset_index()
    group["error"] = np.sqrt(group.squared / (group.n * 2))
    return table, group


def judge(v):
    a1 = v[v.fraction == 1].set_index("rule", verify_integrity=True)
    r = a1.loc[MAIN]
    seeds = [MAIN + " " + str(k) for k in pg.SEEDS]
    ok = bool(
        r.correct >= 0.60 and r.low > 0.50 and a1.loc[seeds, "correct"].min() > 0.50
    )
    targets = [
        a.RIDGE,
        a.FULL,
        a.BARE,
        a.SQUARE,
        a.ONE,
        a.PRIOR,
        a.LAB,
        a.NOGEN,
        a.NOCELL,
    ]
    return {
        "basic": ok,
        "better": {
            k: bool(ok and a1.loc[k, "gain_low"] > 0 and a1.loc[k, "additional"] >= 2)
            for k in targets
        },
    }


def run(check):
    panel = a.frozen()
    t = panel[["key", "family", "fold", "name"]].copy()
    if not t.groupby("fold").key.apply(lambda y: y.is_monotonic_increasing).all():
        raise ValueError("Tie order")
    truth = (
        s.table(s.WIDE / "outcomes.csv")
        .set_index("key", verify_integrity=True)
        .loc[t.key]
        .reset_index()
    )
    y = a.yraw(t)
    details, totals = accuracy(
        t, y, s.table(ROOT / "vectors.csv.gz"), s.table(ROOT / "samples.csv.gz")
    )
    s.save(ROOT / "errors.csv", totals, check)
    s.save(ROOT / "errors_by_fold.csv", details, check)
    labels = (t.name + " (" + t.key + ")").astype(str)
    for key, folder, _ in a.studies():
        hits = truth.flag if key == "warnings" else truth.slot
        if hits.isna().any() or not hits.isin([0, 1]).all():
            raise ValueError("Invalid endpoint")
        t["hit"] = hits.astype(bool)
        score = s.table(ROOT / (key + ".csv.gz"))
        selected = s.table(ROOT / (key + "_picks.csv.gz"))
        a1, picks = a.board(t, score)
        pd.testing.assert_frame_equal(a1, selected, check_exact=True)
        if json.loads((folder / "picks.json").read_text()) != picks:
            raise ValueError("Locked rankings changed")
        lists = [
            one(t, q, selected[selected.fraction == f], f)
            for f, q in score.groupby("fraction")
        ]
        u, b = [pd.concat(a, ignore_index=True) for a in zip(*lists, strict=True)]
        decision = judge(u)
        view = selected.merge(
            truth[
                [
                    "key",
                    "name",
                    "family",
                    "flag",
                    "target",
                    "slot",
                    "listed",
                    "free_peak_min_uM",
                    "exposure",
                    *a.SOURCE[a.D],
                ]
            ],
            on="key",
            validate="m:1",
        )
        view["hit"] = view.key.map(t.set_index("key").hit)
        report = pd.DataFrame(
            {"id": labels, "outcome": np.where(t.hit, "pass", "fail")}
        )
        for f, data in [
            (ROOT / (key + "_summary.csv"), u),
            (ROOT / (key + "_groups.csv"), b),
            (ROOT / (key + "_result.csv.gz"), view),
            (ROOT / (key + "_decision.json"), decision),
            (folder / "outcomes.csv", report),
        ]:
            s.save(f, data, check)
        print(a.D, key, decision, flush=True)
        print(
            u.loc[
                u.rule.isin([MAIN, a.PRIOR, a.RIDGE, a.SQUARE, a.LAB, a.ONE])
                & (u.fraction == 1),
                ["rule", "correct", "low", "high", "hits", "signals", "expected"],
            ]
            .round(3)
            .to_string(index=False)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
