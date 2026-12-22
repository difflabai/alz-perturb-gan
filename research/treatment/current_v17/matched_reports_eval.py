"""Stratify exact odds by trial. Do not count a placebo arm as an extra independent comparison."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import logsumexp

from iteration_scope import local_imports, require_local

with local_imports():
    import matched_reports_counts as c
    import metabolic_math as stat
require_local(c, stat)
P, D, read, stamp, publish = c.P, c.D, c.read, c.stamp, c.publish
HERE = c.HERE
EPS = c.model.r.r.EPS
LIMITS = ("a_lower", "a_upper", "a_n", "b_lower", "b_upper", "b_n")
METHODS = [*c.model.STATES, "first", "second", "coin"]
LOCK = P / "evaluation.json"
OUT = [
    "within",
    "bridge",
    "predictions",
    "trial_errors",
    "pairs",
    "accuracy",
    "omissions",
    "recovery",
    "controls",
]


def trial(r, sense):
    if r.status != "complete" or sense not in (-1, 1):
        raise ValueError("Invalid bounds")
    if not all(0 <= int(getattr(r, k)) == float(getattr(r, k)) for k in LIMITS):
        raise ValueError("Invalid denominators")
    if float(r.a_lower) > float(r.a_upper) or float(r.b_lower) > float(r.b_upper):
        raise ValueError("Reversed bounds")
    return stat.Trial(
        int(r.a_lower if sense < 0 else r.a_upper),
        int(r.a_n),
        int(r.b_upper if sense < 0 else r.b_lower),
        int(r.b_n),
    )


def difference(x, y):
    # Condition on the combined active count to remove the common nuisance odds.
    if not x.useful or not y.useful:
        raise ValueError("No event information")
    total = x.active + y.active
    lo = max(x.lower, total - y.upper)
    hi = min(x.upper, total - y.lower)
    if lo >= hi:
        return {"estimate": np.nan, "low": np.nan, "high": np.nan, "p": np.nan}
    support = np.arange(lo, hi + 1)
    h = (
        x.coefficients()[support - x.lower]
        + y.coefficients()[total - support - y.lower]
    )
    d = support - x.active

    def prob(theta):
        z = h + d * theta
        return np.exp(z - logsumexp(z))

    def solve(f):
        return np.exp(brentq(lambda th: f(prob(th)), -80.0, 80.0))

    w = prob(0.0)
    p = min(1.0, 2.0 * min(w[d <= 0].sum(), w[d >= 0].sum()))
    lower = 0.0 if x.active == lo else solve(lambda w: w[d >= 0].sum() - 0.025)
    upper = np.inf if x.active == hi else solve(lambda w: w[d <= 0].sum() - 0.025)
    est = (
        0.0 if x.active == lo else np.inf if x.active == hi else solve(lambda w: w @ d)
    )
    if not (0 <= lower <= est <= upper and 0 <= p <= 1):
        raise ValueError("Invalid conditional result")
    return {"estimate": est, "low": lower, "high": upper, "p": p}


def describe(r):
    if r.status != "complete":
        return {
            "evidence": False,
            "winner": "",
            "clear": "",
            "low": np.nan,
            "high": np.nan,
        }
    left, right = (trial(r, z) for z in [-1, 1])
    lo = stat.conditional([left])
    hi = stat.conditional([right])
    winner = r.first if right.direction < 0 else r.second if left.direction > 0 else ""
    clear = (
        (r.first if hi["high"] < 1 else r.second if lo["low"] > 1 else "")
        if left.useful and right.useful
        else ""
    )
    if clear and clear != winner:
        raise ValueError("Conflicting directions")
    return {
        "evidence": left.useful or right.useful,
        "winner": winner,
        "clear": clear,
        "low": lo["low"] if left.useful else 0.0 if right.useful else np.nan,
        "high": hi["high"] if right.useful else np.inf if left.useful else np.nan,
    }


def within_and_linked(z):
    obs = z[z.stage.eq("placebo") & z.measure.eq("exact")]
    trials = []
    ratios = []
    for d in c.PROJECTS:
        rows = obs[obs.disease.eq(d)]
        if set(rows.trial) != set(c.LINKS) or not rows.trial.is_unique:
            raise ValueError("Repeated reference comparison")
        index = {}
        for r in rows.itertuples():
            if (
                r.status != "complete"
                or r.first != c.LINKS[r.trial]
                or r.second != "placebo"
                or trial(r, -1) != trial(r, 1)
            ):
                raise ValueError("Incomplete exact inputs")
            v = trial(r, 1)
            index[r.trial] = v
            trials.append(
                dict(
                    disease=d,
                    trial=r.trial,
                    drug=r.first,
                    active=v.active,
                    n=v.n,
                    placebo=v.control,
                    m=v.m,
                    **stat.conditional([v]),
                )
            )
        control = c.PLACEBO[0]
        for ix in c.PLACEBO[1:]:
            ratios.append(
                dict(
                    disease=d,
                    trial=ix,
                    reference=control,
                    first=c.LINKS[ix],
                    second=c.LINKS[control],
                    **difference(index[ix], index[control]),
                )
            )
    panel = pd.DataFrame(ratios)
    if len(panel) != 6:
        raise ValueError("Check multiplicity")
    panel["holm"] = stat.holm(panel.p.to_numpy())
    return pd.DataFrame(trials), panel


def direction(x, methods):
    scores = methods.set_index("drug", verify_integrity=True)
    if (set(x["first"]) | set(x.second)) - set(scores.index):
        raise ValueError("Unexpected treatments")
    q = x[["trial", "stage", "first", "second"]].copy()
    if not q.trial.is_unique:
        raise ValueError("Duplicate question")
    for method in c.model.STATES:
        delta = (
            scores.loc[q["first"], method].to_numpy()
            - scores.loc[q.second, method].to_numpy()
        )
        if not np.isfinite(delta).all():
            raise ValueError("Incomplete model")
        q[method] = np.select(
            [delta > EPS, delta < -EPS], [q["first"], q.second], default=""
        )
    return q


def for_pairs(data):
    out = []
    for (stage, measure, first, second), v in data.groupby(
        ["stage", "measure", "first", "second"], sort=False
    ):
        if not v.trial.is_unique:
            raise ValueError("Same trial reused")
        seen = set(v.winner) - {""}
        win = next(iter(seen)) if len(seen) == 1 else ""
        if any(v[k].nunique() != 1 for k in METHODS if k != "coin"):
            raise ValueError("Prediction mismatch across the pair")
        n = sum(v.clear.eq(win)) if win else 0
        out.append(
            dict(
                stage=stage,
                measure=measure,
                first=first,
                second=second,
                trials=len(v),
                reported=int(v.status.eq("complete").sum()),
                informative=int(v.evidence.sum()),
                conflict=len(seen) > 1,
                winner=win,
                clear_trials=n,
                **{k: v[k].iloc[0] for k in c.model.STATES},
            )
        )
    return pd.DataFrame(out)


def evaluate_set(x, unit, omit=""):
    if x.empty:
        raise ValueError("Empty evaluation")
    for (stage, measure), g in x.groupby(["stage", "measure"], sort=False):
        den = g[g.winner.ne("")]
        for name in METHODS:
            good = (
                float(den.winner.eq(den[name]).sum())
                if name != "coin"
                else len(den) / 2
            )
            yield {
                "stage": stage,
                "measure": measure,
                "unit": unit,
                "omitted": omit,
                "method": name,
                "total": len(g),
                "stable": len(den),
                "unresolved": len(g) - len(den),
                "correct": good,
                "tied": int(den[name].eq("").sum()) if name != "coin" else 0,
                "accuracy": good / len(den) if len(den) else np.nan,
            }


def coverage(t):
    q = []
    for (stage, measure), g in t.groupby(["stage", "measure"], sort=False):
        base = g[g.status.eq("complete")]
        q.append(
            {
                "stage": stage,
                "measure": measure,
                "trials": len(g),
                "complete": len(base),
                "informative": int(g.evidence.sum()),
                "stable": int(g.winner.ne("").sum()),
                "clear": int(g.clear.ne("").sum()),
                "patients": int(
                    pd.to_numeric(base.a_n).sum() + pd.to_numeric(base.b_n).sum()
                ),
                "least": int(
                    pd.to_numeric(base.a_lower).sum()
                    + pd.to_numeric(base.b_lower).sum()
                ),
                "most": int(
                    pd.to_numeric(base.a_upper).sum()
                    + pd.to_numeric(base.b_upper).sum()
                ),
            }
        )
    return pd.DataFrame(q)


def clean(x):
    for k in LIMITS:
        x[k] = pd.to_numeric(x[k].replace("", None), errors="raise")
    return x


def study(z, scores):
    original = clean(z.copy())
    within, bridge = within_and_linked(original)
    x = original[original.disease.eq(D) & original.stage.ne("placebo")].reset_index(
        drop=True
    )
    if not x.trial.value_counts().eq(2).all() or len(x) != 60:
        raise ValueError("Incomplete active panel")
    q = direction(x[x.measure.eq("exact")], scores)
    f = x.merge(q, on=["trial", "stage", "first", "second"], validate="m:1")
    g = pd.concat([f, pd.DataFrame([describe(r) for r in f.itertuples()])], axis=1)
    if set(zip(g["first"], g.second)) & set(zip(g.second, g["first"])):
        raise ValueError("Reverse pair duplication")
    controls = original[
        (original.disease.eq("context")) & (original.status.eq("complete"))
    ].copy()
    pools = pd.concat([g, g.assign(stage="combined")], ignore_index=True)
    pairs = for_pairs(pools)
    acc = pd.DataFrame([*evaluate_set(pools, "trial"), *evaluate_set(pairs, "pair")])
    p = pairs[pairs.stage.eq("combined")]
    dropped = []
    for r in p[p.measure.eq("expanded")].itertuples():
        v = p[~(p["first"].eq(r.first) & p.second.eq(r.second))]
        dropped.extend(evaluate_set(v, "pair", r.first + " / " + r.second))
    omi = pd.DataFrame(dropped)

    def wins(df):
        table = df[
            df.unit.eq("pair") & df.stage.eq("combined") & df.measure.eq("expanded")
        ].pivot(index="omitted", columns="method", values="correct")
        return bool(
            len(table) > 0
            and (table["new"] > table.drop(columns="new").max(axis=1)).all()
        )

    ok = p[
        p.measure.eq("expanded")
        & p.winner.eq(p.new)
        & p.winner.ne("")
        & p.clear_trials.ge(2)
    ]
    rec = {
        "disease": D,
        "choices": len(q),
        "pairs": int(p.measure.eq("expanded").sum()),
        "beats": wins(acc),
        "omissions": wins(omi),
        "repeated": len(ok),
        "ready_for_clinical_review": bool(len(ok) and wins(acc) and wins(omi)),
    }
    return [within, bridge, q, g, pairs, acc, omi, coverage(pools), controls], rec


def run(check):
    z = c.frozen()
    scores = c.model.summarize()
    values, record = study(z, scores)
    files = [P / (k + ".csv") for k in OUT]
    for file, frame in zip(files, values, strict=True):
        publish(file, frame, check)
    proof = {
        str(p.relative_to(HERE)): stamp(p)
        for p in [
            Path(__file__),
            HERE / "metabolic_math.py",
            c.LOCK,
            c.model.LOCK,
            *files,
        ]
    }
    publish(LOCK, {"files": proof, "summary": record}, check)
    print(record)
    print(values[-2].to_string(index=False))
    print(values[1].loc[values[1].disease.eq(D)].round(4).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
