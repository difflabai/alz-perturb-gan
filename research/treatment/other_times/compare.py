"""Score lists only after verifying the prediction lock."""

import argparse
import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from combination import PRIMARY
from local_data import HERE, STUDY, cuts, emit, later, read

REPS = 5000
SEED = 16122026
K = 10
RESERVE = [PRIMARY, PRIMARY + " repeat"]
RETRY = PRIMARY + " retry"


def verify():
    for pair in (HERE / "RANKS.sha256").read_text().splitlines():
        digest, path = pair.split(maxsplit=1)
        if hashlib.sha256((HERE / path).read_bytes()).hexdigest() != digest:
            raise ValueError("frozen file changed " + path)


def joined():
    verify()
    scores = read("predictions.csv.gz")
    if not scores.key.is_unique or not scores.key.is_monotonic_increasing:
        raise ValueError("evaluation order")
    picked = read("picks.csv").set_index("method")
    for method in scores.columns[3:]:
        z = scores.sort_values(method, ascending=False, kind="stable").head(K)
        if picked.loc[method, "keys"] != "|".join(z.key):
            raise ValueError("list changed")
    target = later()
    final = target[target.panel.eq("listed") & target.pert_dose.eq(10)].copy()
    old = read("../repurpose/assays.csv").query("role=='listed'")
    data = (
        scores[["key", "family", "name"]]
        .merge(final, on="key", how="left", validate="1:1")
        .merge(
            old[["key", "target", "target_call", "threshold"]], on="key", validate="1:1"
        )
    )
    if (
        not data.key.equals(scores.key)
        or not data.direct.notna().all()
        or data.target_call.eq("unknown").any()
    ):
        raise ValueError("not fully measured")
    if not data.target.gt(data.threshold).equals(data.target_call.eq("pass")):
        raise ValueError("published test")
    return scores, data


def resample(scores, y, draws=REPS, seed=SEED):
    # One draw per chemical family. Whole families move together across all rankings.
    ids, codes = np.unique(scores.family, return_inverse=True)
    rng = np.random.default_rng(seed)
    copies = rng.multinomial(
        len(ids), np.full(len(ids), 1 / len(ids)), size=draws
    ).astype(np.int16)
    multiplicity = copies[:, codes]
    good = multiplicity.sum(axis=1) >= K
    weights = np.concatenate([np.ones((1, len(y)), dtype=np.int16), multiplicity[good]])
    res = {}
    top = {}
    for method in scores.columns[3:]:
        ranking = np.argsort(-scores[method].to_numpy(), kind="stable")
        n = weights[:, ranking]
        prior = n.cumsum(axis=1, dtype=np.int32) - n
        keep = np.minimum(n, np.maximum(K - prior, 0))
        if not np.all(keep.sum(axis=1) == K):
            raise ValueError("incorrect budget")
        res[method] = keep @ y[ranking] / K
        top[method] = ranking[:K]
        if not np.isclose(res[method][0], np.mean(y[top[method]])):
            raise ValueError("order mismatch")
    return res, top, int((~good).sum())


def interval(y):
    q = np.quantile(y[1:], [0.025, 0.975])
    return {"mean": y[0], "low": q[0], "high": q[1], "draws": len(y) - 1}


def contrast(results, top, drop):
    controls = [k for k in results if not k.startswith(PRIMARY)]
    best = np.max([results[k] for k in controls], axis=0)
    strongest = "|".join(k for k in controls if results[k][0] == best[0])
    out = []
    for rule in [k for k in results if k.startswith(PRIMARY)]:
        for target in [*controls, "best control"]:
            other = best if target == "best control" else results[target]
            overlap = len(set(top[rule]) & set(top[target])) if target in top else ""
            out.append(
                dict(
                    method=rule,
                    reference=target,
                    strongest=strongest,
                    shared=overlap,
                    omitted=drop,
                    **interval(results[rule] - other),
                )
            )
    if "Timing regression" in results:
        rule = "Timing regression"
        for target in [
            "Regression without early",
            "Early regression",
            "Six hours",
            "Six hours PG",
            "Six hours mean",
        ]:
            out.append(
                dict(
                    method=rule,
                    reference=target,
                    strongest=strongest,
                    shared=len(set(top[rule]) & set(top[target])),
                    omitted=drop,
                    **interval(results[rule] - results[target]),
                )
            )
    for test, label in [
        (RESERVE, "both original runs"),
        ([RETRY, RESERVE[1]], "retry and second run"),
    ]:
        if not set(test) <= set(results):
            continue
        a, b = test
        vector = np.minimum(results[a], results[b]) - best
        out.append(
            dict(
                method=label,
                reference="best control",
                strongest=strongest,
                shared="",
                omitted=drop,
                **interval(vector),
            )
        )
    return out


def score_panel(scores, data):
    y = data.direct.to_numpy()
    true = y > cuts()["direct"]
    results, top, drop = resample(scores, y)
    gains = contrast(results, top, drop)
    data = data.copy()
    d = cuts()["direct"]
    p = cuts()["separate"]
    data["split"] = data["first"].gt(d) & data.later_direct.gt(d)
    data["split_pg"] = data.first_pg.gt(p) & data.later_separate.gt(p)
    data["split_clear"] = data.split & data.growth.eq("clear")
    data["adjusted"] = data.adjusted_direct.gt(d).where(data.adjusted_direct.notna())
    data["adjusted_pg"] = data.adjusted_separate.gt(p).where(
        data.adjusted_separate.notna()
    )
    data["matched"] = data.direct.gt(d) & data.separate.gt(p)
    methods = []
    details = []
    for m, idx in top.items():
        sample = data.iloc[idx]
        labels = data.target_call.eq("pass")

        def ap(calls, m=m):
            return (
                average_precision_score(calls, scores[m]) if np.any(calls) else np.nan
            )

        methods.append(
            dict(
                method=m,
                compounds=len(data),
                families=data.family.nunique(),
                positives=int(true.sum()),
                hit_count=int(true[idx].sum()),
                **interval(results[m]),
                omitted=drop,
                average_precision=ap(true),
                precision_baseline=float(true.mean()),
                all_mean=float(y.mean()),
                repeated=int(
                    (sample.repeat_direct & sample.direct.gt(cuts()["direct"])).sum()
                ),
                first_hits=sample["first"].gt(d).sum(),
                later_hits=sample.later_direct.gt(d).sum(),
                split=sample.split.sum(),
                split_pg=sample.split_pg.sum(),
                split_clear=sample.split_clear.sum(),
                hits_with_split=(sample.direct.gt(d) & sample.split).sum(),
                adjusted_missing=sample.adjusted.isna().sum(),
                hits_after_adjustment=(
                    sample.direct.gt(d) & sample.adjusted.eq(True)
                ).sum(),
                hits_with_growth=(
                    sample.direct.gt(d) & sample.growth.eq("clear")
                ).sum(),
                hits_with_warning=(
                    sample.direct.gt(d) & sample.growth.eq("warning")
                ).sum(),
                hits_with_both=sample.matched.sum(),
                growth_warnings=sample.growth.eq("warning").sum(),
                growth_unknown=sample.growth.eq("unknown").sum(),
                repeated_clear=int(
                    (
                        sample.direct.gt(cuts()["direct"])
                        & sample.repeat_direct
                        & sample.growth.eq("clear")
                    ).sum()
                ),
                repeat_missing=sample.plates.lt(2).sum(),
                original_mean=sample.target.mean(),
                original_hits=int(labels.iloc[idx].sum()),
                original_precision=ap(labels),
                first_overlap=len(set(idx) & set(top[PRIMARY]))
                if PRIMARY in top
                else np.nan,
                second_overlap=len(set(idx) & set(top[RESERVE[1]]))
                if RESERVE[1] in top
                else np.nan,
                tied_at_10=int((scores[m] == scores[m].iloc[idx[-1]]).sum()),
            )
        )
        for pos, i in enumerate(idx, 1):
            r = data.iloc[i]
            details.append(
                {
                    "method": m,
                    "position": pos,
                    "key": r.key,
                    "name": r["name"],
                    "family": r.family,
                    "score": scores[m].iloc[i],
                    "gene": y[i],
                    "hit": int(true[i]),
                    "plates": r.plates,
                    "repeated": int(bool(r.repeat_direct) and true[i]),
                    "split": int(r.split),
                    "split_pg": int(r.split_pg),
                    "adjusted": r.adjusted,
                    "adjusted_pg": r.adjusted_pg,
                    "both": int(r.matched),
                    "growth": r.growth,
                    "original": r.target_call,
                }
            )
    win = [r for r in gains if r["method"] == "both original runs"]
    total = {
        "test": len(data),
        "families": data.family.nunique(),
        "methods": len(top),
        "controls": sum(not m.startswith(PRIMARY) for m in top),
        "positives": int(true.sum()),
        "distinct_lists": len({tuple(sorted(order)) for order in top.values()}),
        "average": float(y.mean()),
        "trials": REPS,
        "omitted": drop,
        "complete": int(set(RESERVE) <= set(top)),
        "advance": int(bool(win) and win[0]["low"] > 0 and win[0]["mean"] > 0),
    }
    return (
        pd.DataFrame(methods),
        pd.DataFrame(details),
        pd.DataFrame(
            gains,
            columns=[
                "method",
                "reference",
                "strongest",
                "shared",
                "omitted",
                "mean",
                "low",
                "high",
                "draws",
            ],
        ),
        total,
    )


def run(check):
    predictions, observed = joined()
    stats, details, tests, result = score_panel(predictions, observed)
    emit("methods.csv", stats, check)
    emit("observed.csv", observed, check)
    emit("selections.csv.gz", details, check)
    emit("contrasts.csv.gz", tests, check)
    emit("decision.csv", pd.DataFrame([result]), check)
    print(STUDY, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
