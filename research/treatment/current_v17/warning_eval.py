"""Score archived held-family predictions against the earlier warnings."""

import argparse
import json

import numpy as np
import pandas as pd

import warning_fit as fit
import warning_model as m
import warning_sources as s

B = 10000


def bootstrap(family, i, j, credit, draws=B):
    if not len(i) or not np.isfinite(credit).all():
        raise ValueError("No usable pairs")
    fam, ix = np.unique(family, return_inverse=True)
    if (ix[i] == ix[j]).any():
        raise ValueError("Within-family pair")
    codes, back, n = np.unique(
        ix[i] * len(fam) + ix[j], return_inverse=True, return_counts=True
    )
    left, right = np.divmod(codes, len(fam))
    totals = np.column_stack([np.bincount(back, weights=v) for v in credit.T])
    a = np.random.default_rng(m.SEED).multinomial(
        len(fam), np.full(len(fam), 1 / len(fam)), size=draws
    )
    values = []
    for start in range(0, draws, 128):
        g = a[start : start + 128]
        r = (g[:, left] * g[:, right]).astype(float)
        denom = r @ n
        keep = denom > 0
        values.append((r[keep] @ totals) / denom[keep, None])
    return np.vstack(values)


def orientation(score, i, j):
    diff = score[i] - score[j]
    return (diff > 0) + 0.5 * (diff == 0)


def rates(group, family, y, score):
    i, j = m.pairs(group, family, y)
    credit = orientation(score, i, j)
    summary = credit.mean(axis=0)
    _, which, cnt = np.unique(family, return_inverse=True, return_counts=True)
    pos = np.bincount(which, weights=y, minlength=len(cnt))
    neg = cnt - pos
    # Each family contributes one unit of mass per observed class.
    w = 1 / (pos[which[i]] * neg[which[j]])
    balanced = np.average(credit, axis=0, weights=w)
    keep = (which[i] != np.argmax(cnt)) & (which[j] != np.argmax(cnt))
    reduced = credit[keep].mean(0)
    return i, j, credit, summary, balanced, reduced


def quantiles(x):
    return np.quantile(x, [0.025, 0.975], axis=0)


def top(table, score, n):
    winner = np.zeros_like(score, dtype=bool)
    for k in range(s.SPLITS):
        ix = np.flatnonzero(table.fold.to_numpy() == k)
        # Data are ordered by full key.
        order = np.argsort(-score[ix], axis=0, kind="stable")[:n]
        winner[ix[order], np.arange(score.shape[1])] = True
    return winner


def evaluate(t, q, fraction, draws=B):
    if (
        not t.key.is_monotonic_increasing
        or not q.key.equals(t.key)
        or not t.fold.equals(q.fold)
    ):
        raise ValueError("Changed test rows")
    y = t.flag.to_numpy(int)
    family = t.family.to_numpy()
    group = t.fold.to_numpy()
    score = q[m.NAMES].to_numpy(float)
    i, j, credit, summary, balanced, reduced = rates(group, family, y, score)
    winners = top(t, score, m.N)
    counts = y @ winners
    top_lab = t.slot.eq(1).to_numpy(int) @ winners
    repeated = t.later.eq(1).to_numpy(int) @ winners
    registered = t.usable_listing.to_numpy(int) @ winners
    flags = np.array([(group[i] == k).sum() for k in range(s.SPLITS)])
    n = len(m.NAMES)
    out = pd.DataFrame(
        {
            "fraction": fraction,
            "rule": m.NAMES,
            "correct": summary,
            "pairs": len(i),
            "tie": (credit == 0.5).mean(0),
            "balanced": balanced,
            "without_biggest": reduced,
            "found": counts,
            "choices": winners.sum(0),
            "missed": y.sum() - counts,
            "earlier_target": top_lab,
            "verified_product": registered,
            "later_pos": repeated,
            "difference": summary[0] - summary,
        }
    )
    if fraction == 1:
        boot = bootstrap(family, i, j, credit, draws)
        if len(boot) < draws * 0.95:
            raise ValueError("Too few valid draws")
        out["draws"] = len(boot)
        out["skipped"] = draws - len(boot)
        out["low"], out["high"] = quantiles(boot)
        out["lower_gap"], out["upper_gap"] = quantiles(boot[:, [0]] - boot)
    parts = []
    for k in range(s.SPLITS):
        ii = group == k
        if (group[i] == k).sum() != flags[k]:
            raise ValueError("Count mismatch")
        part = credit[group[i] == k].mean(0) if flags[k] else np.full(n, np.nan)
        parts.append(
            pd.DataFrame(
                {
                    "fraction": fraction,
                    "fold": k,
                    "rule": m.NAMES,
                    "n": int(ii.sum()),
                    "families": t.family[ii].nunique(),
                    "warnings": int(y[ii].sum()),
                    "pairs": flags[k],
                    "correct": part,
                    "found": y[ii] @ winners[ii],
                }
            )
        )
    return out, pd.concat(parts, ignore_index=True), winners


def outcome(t):
    obs = s.table(s.WIDE / "outcomes.csv").sort_values("key").reset_index(drop=True)
    if not obs[["key", "name", "family"]].equals(t[["key", "name", "family"]]):
        raise ValueError("Changed primary record")
    expected = fit.cr.evaluate.call(obs, s.D)
    if not expected.flag.equals(obs.flag) or not obs.outcome.equals(expected.outcome):
        raise ValueError("Changed target")
    if (len(obs), int(obs.flag.sum())) != s.SCREEN[s.D]:
        raise ValueError("Different panel")
    z = t.copy()
    z["later"] = np.nan
    if s.D == "alz":
        a = s.table(s.WIDE / "later.csv")[["key", "later"]].drop_duplicates()
        if len(a) != 80 or not a.key.is_unique or a.later.sum() != 25:
            raise ValueError("Changed later coverage")
        z["later"] = z.key.map(a.set_index("key").later)
    if s.D == "copd":
        z["later"] = obs.repurchase_increased_growth
    extra = obs.drop(columns=z.columns.intersection(obs.columns))
    z = pd.concat([z, extra], axis=1)
    if not z.id.equals(z.name + " (" + z.key + ")"):
        raise ValueError("Different IDs")
    return z


def coverage(t):
    any_data = t.rna | t.image | t["count"]
    all_data = t.rna & t.image & t["count"]
    rows = []
    for key, mask in [
        ("all", t.key.notna()),
        ("strict", t.strict),
        ("usable listing", t.usable_listing),
        ("RNA", t.rna),
        ("JUMP", t.image),
        ("A549", t["count"]),
        ("all three", all_data),
        ("any measured", any_data),
        ("first images", any_data & ~t.rna),
        ("none", ~any_data),
        ("connectivity link only for JUMP", t.connectivity_only.notna()),
    ]:
        p = t[mask]
        rows.append(
            {
                "group": key,
                "n": len(p),
                "families": p.family.nunique(),
                "warnings": int(p.flag.sum()),
                "warned_families": p.family[p.flag].nunique(),
                "earlier_target": int(p.slot.eq(1).sum()),
                "listed": int(p.usable_listing.sum()),
            }
        )
    return pd.DataFrame(rows)


def decision(full):
    y = full.set_index("rule")
    a = y.loc[m.MAIN]
    refs = y.drop(index=[m.MAIN, *m.SEPARATE, *m.NULLS])
    tests = {
        "above_60": bool(a.correct >= 0.60),
        "clear_of_chance": bool(a.low > 0.5),
        "seeds": bool((y.loc[m.SEPARATE].correct > 0.5).all()),
        "pairs": bool((refs.lower_gap > 0).all()),
        "choices": bool((refs.found <= a.found).all()),
    }
    return {
        "conditions": tests,
        "advance": all(tests.values()),
        "best_pairs": refs.correct.idxmax(),
        "best_choices": refs.index[refs.found.eq(refs.found.max())].tolist(),
    }


def run(check):
    t, z = fit.frozen()
    t = outcome(t)
    summaries, groups = [], []
    for a in m.FRACTIONS:
        q = z[z.fraction.eq(a)].sort_values("key").reset_index(drop=True)
        summary, detail, picks = evaluate(t, q, a)
        summaries.append(summary)
        groups.append(detail)
    data = pd.concat(summaries, ignore_index=True)
    ruled = json.loads((fit.ROUND / "picks.json").read_text())
    for j, name in enumerate(m.NAMES):
        if len(ruled[name]) != s.SPLITS * m.N or set(ruled[name]) != set(
            t.id[picks[:, j]]
        ):
            raise ValueError("Unfrozen selection")
    t["chosen"] = picks[:, 0]
    t["pg_score"] = q[m.MAIN]
    t["pg_rank"] = (
        q.groupby("fold")[m.MAIN].rank(method="first", ascending=False).astype(int)
    )
    if not t.pg_rank.le(m.N).equals(t.chosen):
        raise ValueError("Rank changed")
    output = (
        t[["id"]].assign(outcome=np.where(t.flag, "pass", "fail")).sort_values("id")
    )
    view = [
        "name",
        "id",
        "key",
        "fold",
        "family",
        "flag",
        "slot",
        "later",
        "earlier",
        "chosen",
        "pg_rank",
        "pg_score",
        "usable_listing",
        "exposure",
        "rna",
        "image",
        "low",
        "high",
    ]
    selected = []
    for j, name in enumerate(m.NAMES):
        g = t[view].loc[picks[:, j]].copy()
        g.insert(0, "rule", name)
        g["score"] = q[name][picks[:, j]]
        g["rank"] = (
            g.groupby("fold").score.rank(method="first", ascending=False).astype(int)
        )
        selected.append(g.sort_values(["fold", "rank"]))
    for file, value in [
        ("summary.csv", data),
        ("folds.csv", pd.concat(groups, ignore_index=True)),
        ("outcomes.csv", t),
        ("choices.csv", pd.concat(selected, ignore_index=True)),
        ("coverage.csv", coverage(t)),
        ("decision.json", decision(summary)),
        (fit.ROUND / "outcomes.csv", output),
    ]:
        s.save(file, value, check)
    print(s.D, len(t), int(t.flag.sum()), decision(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
