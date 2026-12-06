"""Evaluate outcome-blind forecasts of falling short at the next functional assessment."""

import hashlib
import json
import math
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from train import FORMULATION, ROOT, model_changes, participants, split


def probabilities(draws, query):
    """Add an arm's distribution of changes to each person's current measurement."""
    needed = (query.target - query.current).to_numpy()
    return np.array(
        [np.mean(draws[arm] < cut) for arm, cut in zip(query.arm, needed, strict=True)]
    )


def features(rows, classes, center, scale):
    margin = ((rows.current - rows.target) - center) / scale
    return np.column_stack([margin] + [rows.arm.eq(a).astype(float) for a in classes])


def predict(train, query, fold):
    if "final" in query:
        raise ValueError("Evaluation outcomes in forecast inputs")
    out = pd.DataFrame(index=query.index)
    out["carry_forward"] = (query.current < query.target).astype(float)
    changes = train.final - train.current
    out["arm_changes"] = probabilities(
        {a: changes[train.arm == a].to_numpy() for a in train.arm.unique()}, query
    )
    margin = train.current - train.target
    center = margin.mean()
    scale = margin.std(ddof=0) or 1.0
    arms = sorted(train.arm.unique())
    event = train.final.lt(train.target).astype(int)
    if event.nunique() == 1:
        out["logistic"] = (event.sum() + 0.5) / (len(event) + 1)
    else:
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
        model.fit(features(train, arms, center, scale), event)
        out["logistic"] = model.predict_proba(features(query, arms, center, scale))[
            :, 1
        ]
    for variant in FORMULATION["variants"]:
        risks = [
            probabilities(model_changes(train, fold, variant, seed, True), query)
            for seed in FORMULATION["seeds"]
        ]
        out[variant] = np.mean(risks, axis=0)
    if not np.isfinite(out).all().all() or not ((out >= 0) & (out <= 1)).all().all():
        raise ValueError("Invalid predicted probabilities")
    return out


def summarize(data, folds):
    metrics = []
    review = []
    receipts = []
    for fold, predictions in folds:
        if not predictions.index.is_unique:
            raise ValueError("Repeated participant")
        final = data.loc[predictions.index]
        observed = final.final.notna()
        event = final.final.lt(final.target)
        for method, risk in predictions.items():
            loss = (risk - event.astype(float)) ** 2
            metrics.append(
                dict(
                    fold=fold,
                    method=method,
                    eligible=len(risk),
                    observed=int(observed.sum()),
                    shortfalls=int(event[observed].sum()),
                    brier=float(loss[observed].mean()),
                )
            )
            # All input frames are sorted by participant hash. The stable sort keeps
            # that order inside tied probabilities, including ties at the boundary.
            flagged = risk.sort_values(ascending=False, kind="stable").index[
                : math.ceil(len(risk) / 3)
            ]
            found = int(event.loc[flagged].sum())
            unknown = int((~observed.loc[flagged]).sum())
            review.append(
                dict(
                    fold=fold,
                    method=method,
                    eligible=len(risk),
                    flagged=len(flagged),
                    identified=found,
                    unknown=unknown,
                    missed_documented=int(event.sum()) - found,
                )
            )
            receipts.append(
                dict(
                    fold=fold,
                    method=method,
                    n=len(risk),
                    forecast_sha256=hashlib.sha256(
                        risk.to_csv(float_format="%.15g", lineterminator="\n").encode()
                    ).hexdigest(),
                )
            )
    by_fold = pd.DataFrame(metrics)
    by_fold.to_csv(ROOT / "fold_scores.csv", index=False)
    rtable = pd.DataFrame(review)
    rtable.to_csv(ROOT / "review_folds.csv", index=False)
    pd.DataFrame(receipts).to_csv(ROOT / "forecast_receipts.csv", index=False)
    # Each missing binary outcome can take either value. Pair the losses on
    # the same person before taking extrema so the bounds retain that constraint.
    all_risks = pd.concat([predictions for _, predictions in folds])
    observed_rows = data.loc[all_risks.index]
    measured = observed_rows.final.notna()
    events = observed_rows.final.lt(observed_rows.target).astype(float)
    bounds = []
    for method in ["arm_changes", "logistic", "carry_forward"]:
        active = all_risks.primary
        other = all_risks[method]
        known = (
            (active[measured] - events[measured]) ** 2
            - (other[measured] - events[measured]) ** 2
        ).sum()
        at_zero = active[~measured] ** 2 - other[~measured] ** 2
        at_one = (1 - active[~measured]) ** 2 - (1 - other[~measured]) ** 2
        bounds.append(
            dict(
                reference=method,
                eligible=len(active),
                missing=int((~measured).sum()),
                primary_minus_reference_observed=known / measured.sum(),
                lower=(known + np.minimum(at_zero, at_one).sum()) / len(active),
                upper=(known + np.maximum(at_zero, at_one).sum()) / len(active),
            )
        )
    pd.DataFrame(bounds).to_csv(ROOT / "missing_score_bounds.csv", index=False)
    overall = []
    for method, g in by_fold.groupby("method"):
        counts = rtable.loc[rtable.method == method].sum(numeric_only=True)
        overall.append(
            dict(
                method=method,
                eligible=int(g.eligible.sum()),
                observed=int(g.observed.sum()),
                shortfalls=int(g.shortfalls.sum()),
                brier=np.average(g.brier, weights=g.observed),
                flagged=int(counts.flagged),
                documented_shortfalls_flagged=int(counts.identified),
                missing_flagged=int(counts.unknown),
                lower_yield=counts.identified / counts.flagged,
                upper_yield=(counts.identified + counts.unknown) / counts.flagged,
            )
        )
    results = pd.DataFrame(overall).set_index("method")
    results.to_csv(ROOT / "overall.csv")
    table = by_fold.pivot(index="fold", columns="method", values="brier")
    passes = {
        m: bool(
            (table.primary < table[m]).all()
            and results.loc["primary", "brier"] < results.loc[m, "brier"]
        )
        for m in ["logistic", "arm_changes"]
    }
    (ROOT / "decision.json").write_text(
        json.dumps(
            dict(
                primary_better_in_all_folds_and_overall=passes,
                advance_to_external_test=all(passes.values()),
            ),
            indent=2,
        )
        + "\n"
    )


def main():
    data = participants()
    folds = []
    for fold in range(3):
        train, query = split(data, fold)
        folds.append((fold, predict(train, query, fold)))
    eligible = data.dropna(subset=["current", "target"]).index
    all_test = pd.Index([key for _, pred in folds for key in pred.index])
    if all_test.has_duplicates or set(all_test) != set(eligible):
        raise ValueError("Incomplete out-of-fold coverage")
    summarize(data, folds)


if __name__ == "__main__":
    main()
