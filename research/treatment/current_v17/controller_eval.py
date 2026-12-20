"""Evaluate the locked warning lists, then diagnose selection with held-label hindsight."""

import argparse
import gzip
import json

import numpy as np
import pandas as pd

import controller_fit as c
import warning_eval as original
from controller_fit import (
    BINARY,
    EARLIER,
    LEVEL,
    MAIN,
    NEW,
    OLD,
    PG,
    ROOT,
    ROUND,
    TOY,
    m,
    name,
    s,
)


def one(t, q):
    if not np.array_equal(q.key, t.key) or not np.array_equal(q.fold, t.fold):
        raise ValueError("Different panel")
    frac = q.fraction.unique().item()
    names = c.rules(q)
    score = q[names].to_numpy(float)
    winners = original.top(t, score, m.N)
    y = t.flag.to_numpy(int)
    group = t.fold.to_numpy()
    family = t.family.to_numpy()
    i, j, credit, acc, bal, small = original.rates(group, family, y, score)
    found = y @ winners
    chance = sum(m.N * y[group == k].mean() for k in range(s.SPLITS))
    unique = [len(set(family[v & (y == 1)])) for v in winners.T]
    if not np.all(winners.sum(0) == c.N):
        raise ValueError("Budget")
    result = pd.DataFrame(
        {
            "fraction": frac,
            "rule": names,
            "pairs": len(i),
            "correct": acc,
            "balanced": bal,
            "without_biggest": small,
            "found": found,
            "families": unique,
            "choices": c.N,
            "above_chance": found - chance,
            "warning_free": c.N - found,
            "expected": chance,
            "matches": winners[:, names.index(MAIN)].astype(int) @ winners,
        }
    )
    # Across 10,000 identical whole-family draws for both rules.
    gaps = []
    if frac == 1:
        boot = original.bootstrap(family, i, j, credit)
        result["low"], result["high"] = original.quantiles(boot)
        result["draws"] = len(boot)
        for lhs in [MAIN, NEW, EARLIER, OLD]:
            k = names.index(lhs)
            lo, hi = original.quantiles(boot[:, [k]] - boot)
            gaps.append(
                pd.DataFrame(
                    {
                        "test": lhs,
                        "reference": names,
                        "gain": acc[k] - acc,
                        "low": lo,
                        "high": hi,
                        "extra": found[k] - found,
                        "shared": winners[:, k].astype(int) @ winners,
                    }
                )
            )
    # For the artificial task, use its own known ordering. No warning labels enter.
    i0, j0 = c.ordered(group, family, q.known.to_numpy())
    artificial = c.rules(q, True)
    synth = pd.DataFrame(
        {
            "fraction": frac,
            "rule": artificial,
            "pairs": len(i0),
            "correct": original.orientation(q[artificial].to_numpy(), i0, j0).mean(
                axis=0
            ),
        }
    )
    by = []
    for k in range(s.SPLITS):
        select = group == k
        pairs = group[i] == k
        if not pairs.any():
            raise ValueError("No warning pairs")
        by.append(
            pd.DataFrame(
                {
                    "fold": k,
                    "fraction": frac,
                    "rule": names,
                    "n": int(select.sum()),
                    "flags": int(y[select].sum()),
                    "pairs": int(pairs.sum()),
                    "correct": credit[pairs].mean(axis=0),
                    "found": y[select] @ winners[select],
                }
            )
        )
    return result, synth, pd.concat(by, ignore_index=True), gaps


def upper(t, study, q):
    """Do not return a weight, drug, list or index chosen with test labels."""
    alpha = q.fraction.unique().item()
    y = t.flag.to_numpy(int)
    sums = []
    for fold in range(s.SPLITS):
        tr, te = study.split(fold, alpha)
        pairs = m.pairs(study.group[te], study.family[te], y[te])
        if not len(pairs[0]):
            raise ValueError("No held pairs")
        for mode, _, z, _ in c.features(t, study, tr, te):
            if mode == TOY:
                continue
            path = c.file(mode, fold, alpha)
            rec = json.loads(gzip.decompress(path.read_bytes()))
            if (
                rec["test"] != t.key.iloc[te].tolist()
                or rec["training"] != t.key.iloc[tr].tolist()
            ):
                raise ValueError("Changes to split")
            ex = np.random.default_rng(m.SEED).uniform(-1, 1, (64, 16))[rec["selected"]]
            original_scores = q[name(mode, c.INC)].to_numpy()[te, None]
            base = m.quality(original_scores, pairs).item()
            for seed, log in zip(m.SEEDS, rec["runs"], strict=True):
                for rule, w in c.banks(seed, ex, log).items():
                    # Match the normalization and ordering used in deployment.
                    scores = np.column_stack([z @ m.unit(a) for a in w])
                    val = m.quality(scores, pairs)
                    actual = q[name(mode, rule, False, seed)].to_numpy()[te]
                    chosen = m.quality(actual[:, None], pairs).item()
                    expected = val[log["choices"][rule]["index"]]
                    if expected != chosen or chosen > max(val):
                        raise ValueError("Original choice changed")
                    kept = q[name(mode, rule, True, seed)].to_numpy()[te]
                    used = m.quality(kept[:, None], pairs).item()
                    sums.append(
                        {
                            "fraction": alpha,
                            "fold": fold,
                            "target": mode,
                            "method": rule,
                            "seed": seed,
                            "pairs": len(pairs[0]),
                            "starting": base,
                            "selected": chosen,
                            "retained": used,
                            "mean": val.mean(),
                            "upper": max(val),
                            "with_start": max(base, max(val)),
                            "improved": int((val > base).sum()),
                            "lost": max(val) - chosen,
                        }
                    )
    return pd.DataFrame(sums)


def weighted(df):
    result = []
    metrics = [
        "starting",
        "selected",
        "retained",
        "mean",
        "upper",
        "with_start",
        "improved",
        "lost",
    ]
    for key, a in df.groupby(["fraction", "target", "method", "seed"]):
        if len(a) != s.SPLITS:
            raise ValueError("Missing fold")
        val = np.average(a[metrics], axis=0, weights=a.pairs)
        result.append(
            dict(
                fraction=key[0],
                target=key[1],
                method=key[2],
                seed=key[3],
                pairs=a.pairs.sum(),
                **dict(zip(metrics, val, strict=True)),
            )
        )
    return pd.DataFrame(result)


def judge(summary, gaps, artificial):
    g = gaps.set_index(["test", "reference"], verify_integrity=True)
    t = summary[summary.fraction.eq(1)].set_index("rule", verify_integrity=True)
    u = (
        artificial[artificial.fraction.eq(1)]
        .set_index("rule", verify_integrity=True)
        .correct
    )

    def seednames(label):
        for arm in (LEVEL, BINARY, TOY):
            for k in c.STRATEGIES:
                for keep in [True, False]:
                    if name(arm, k, keep) == label:
                        return [name(arm, k, keep, seed) for seed in m.SEEDS]
        return [label] * len(m.SEEDS)

    def floor(key):
        v = t.loc[key]
        return bool(
            v.correct >= 0.60
            and v.low > 0.5
            and v.families >= 3
            and v.found >= 3
            and v.found >= 2 * v.expected
            and min(t.loc[seednames(key), "correct"]) > 0.5
        )

    def better(left, right):
        v = g.loc[(left, right)]
        a, b = (t.loc[seednames(k), "correct"].to_numpy() for k in [left, right])
        return bool(floor(left) and v.low > 0 and v.extra >= 2 and np.all(a > b))

    refs = (
        [name(LEVEL, k) for k in [c.INC, c.MEAN, c.REG]]
        + [name(BINARY, c.REG)]
        + [name(LEVEL, k, True) for k in [c.RANDOM, c.LOCAL]]
    )
    simple = name(BINARY, c.SIMPLE)
    notes = {
        "keep_warning": better(EARLIER, OLD),
        "keep_reading": better(MAIN, NEW),
        "use_reading_keep": better(MAIN, EARLIER),
        "use_reading_forced": better(NEW, OLD),
    }
    controls = {k: better(MAIN, k) for k in refs}
    return {
        "study": s.D,
        "primary": MAIN,
        "minimum": floor(MAIN),
        "constructed": bool(min(u[seednames(name(TOY, PG, True))]) >= 0.70),
        "synthetic_by_seed": {
            str(seed): float(u[name(TOY, PG, True, seed)]) for seed in m.SEEDS
        },
        "changes": notes,
        "comparisons": controls,
        "control": simple,
        "beats_control": better(MAIN, simple),
        "search_advantage": all(controls.values()),
        "advance": bool(
            all(controls.values())
            and better(MAIN, simple)
            and notes["keep_reading"]
            and notes["use_reading_keep"]
            and better(MAIN, OLD)
        ),
    }


def run(check):
    a, z, top = c.frozen()
    t = original.outcome(a)
    study = c.fit.study(a)
    o = []
    hindsight = []
    for f in m.FRACTIONS:
        q = z[z.fraction.eq(f)].reset_index(drop=True)
        o.append(one(t, q))
        hindsight.append(upper(t, study, q))
    scores, art, fg, g = zip(*o, strict=True)
    summary = pd.concat(scores, ignore_index=True)
    artificial = pd.concat(art, ignore_index=True)
    by = pd.concat(fg, ignore_index=True)
    gaps = pd.concat([a for b in g for a in b], ignore_index=True)
    hi = pd.concat(hindsight, ignore_index=True)
    info = judge(summary, gaps, artificial)
    # Match all original primary and seed estimates.
    earlier = s.table("summary.csv").set_index(["fraction", "rule"])
    rec = summary.set_index(["fraction", "rule"], verify_integrity=True)
    for f in m.FRACTIONS:
        for rule in [PG, *m.SEPARATE, c.INC, c.MEAN, c.RANDOM, c.LOCAL]:
            cols = ["correct", "balanced", "without_biggest", "found", "pairs"] + (
                ["low", "high"] if f == 1 else []
            )
            np.testing.assert_array_equal(
                rec.loc[(f, name(BINARY, rule)), cols].to_numpy(float),
                earlier.loc[(f, rule), cols].to_numpy(float),
            )
    link = t[
        [
            "key",
            "family",
            "flag",
            "slot",
            "later",
            "usable_listing",
            "exposure",
            "screen_um",
            "free_peak_min_uM",
            "free_peak_max_uM",
        ]
    ]
    out = top.merge(link, on="key", validate="m:1")
    audit = out.groupby(["fraction", "rule"]).flag.sum().reindex(rec.index)
    np.testing.assert_array_equal(audit, rec.found)
    decisions = pd.DataFrame({"id": t.id, "outcome": np.where(t.flag, "pass", "fail")})
    files = {
        "summary.csv": summary,
        "paired.csv": gaps,
        "folds.csv.gz": by,
        "known.csv": artificial,
        "diagnosis.csv": weighted(hi),
        "limits.csv": hi,
        "results.csv.gz": out,
        "decision.json": info,
    }
    for k, v in files.items():
        s.save(ROOT / k, v, check)
    s.save(ROUND / "outcomes.csv", decisions, check)
    print(s.D, info["constructed"], info["advance"], flush=True)
    print(
        summary.loc[
            summary.rule.isin([OLD, EARLIER, NEW, MAIN]),
            ["fraction", "rule", "correct", "found"],
        ]
        .tail(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
