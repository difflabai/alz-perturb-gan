"""Score frozen participant forecasts after the follow-up visit is unlocked."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from visits import HERE, load_visits, output

KEY = ["arm", "number", "fold"]
PRIMARY = "primary_3000"


def randomized(d):
    rows = []
    for endpoint in ["learning", "recall", "cdr"]:
        g = d[endpoint + "56"] - d[endpoint]
        a, b = [g[d.arm.eq(arm)].dropna().to_numpy() for arm in ("active", "placebo")]
        var_a, var_b = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        df = (var_a + var_b) ** 2 / (var_a**2 / (len(a) - 1) + var_b**2 / (len(b) - 1))
        diff = a.mean() - b.mean()
        margin = t.ppf(0.975, df) * np.sqrt(var_a + var_b)
        rows.append(
            [
                endpoint,
                len(a),
                len(b),
                a.mean(),
                b.mean(),
                diff,
                diff - margin,
                diff + margin,
            ]
        )
    return pd.DataFrame(
        rows,
        columns=[
            "endpoint",
            "active_n",
            "placebo_n",
            "active_change",
            "placebo_change",
            "difference",
            "lo",
            "hi",
        ],
    )


def sensitivity(d):
    known = d.dropna(subset=["recall56"])
    x = np.column_stack([np.ones(len(known)), known.arm.eq("active"), known.recall])
    y = known.recall56.to_numpy()
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    df = len(y) - x.shape[1]
    se = np.sqrt(np.linalg.inv(x.T @ x)[1, 1] * np.sum((y - x @ beta) ** 2) / df)
    q = t.ppf(0.975, df) * se
    bounds = {}
    for arm in ("active", "placebo"):
        subset = d[d.arm.eq(arm)]
        bounds[arm] = [
            (subset.recall56.fillna(v) - subset.recall).mean() for v in (0, 10)
        ]
    left, right = bounds["active"], bounds["placebo"]
    return pd.DataFrame(
        [
            ["adjusted_difference", beta[1], beta[1] - q, beta[1] + q],
            ["missing_score_extremes", np.nan, left[0] - right[1], left[1] - right[0]],
        ],
        columns=["analysis", "estimate", "lower", "upper"],
    )


def retention(d):
    rows = []
    for arm, subset in d.groupby("arm"):
        early, late = subset.gain28, subset.recall56 - subset.recall
        both = early.notna() & late.notna()
        for threshold in (1, 2):
            rows.append(
                [
                    arm,
                    threshold,
                    len(subset),
                    early.count(),
                    int((early >= threshold).sum()),
                    late.count(),
                    int((late >= threshold).sum()),
                    int(both.sum()),
                    int(((early >= threshold) & (late >= threshold)).sum()),
                    int((both & (early < threshold) & (late >= threshold)).sum()),
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "arm",
            "threshold",
            "randomized",
            "early_n",
            "early_gain",
            "late_n",
            "late_gain",
            "both_n",
            "both_gain",
            "late_only",
        ],
    )


def scores(d, forecasts):
    methods = {
        name: g.merge(d, on=KEY, validate="one_to_one")
        .sort_values(KEY)
        .reset_index(drop=True)
        for name, g in forecasts.groupby("method")
    }
    primary = methods[PRIMARY]
    a = np.flatnonzero(primary.arm.eq("active") & primary.recall56.notna())
    b = np.flatnonzero(primary.arm.eq("placebo") & primary.recall56.notna())
    rng = np.random.default_rng(56002)
    index_a = rng.choice(a, size=(20000, len(a)))
    index_b = rng.choice(b, size=(20000, len(b)))
    y = (primary.recall56 - primary.recall).to_numpy()

    def value(selection):
        g = np.asarray(selection) * y
        return g[a].mean() - g[b].mean(), g[index_a].mean(axis=1) - g[index_b].mean(
            axis=1
        )

    offers = {k: v.offer.to_numpy() for k, v in methods.items()}
    offers.update(everyone=np.ones(len(y)), nobody=np.zeros(len(y)))
    values = {k: value(v) for k, v in offers.items()}
    policy = []
    for name, selection in offers.items():
        point, draws = values[name]
        delta = values[PRIMARY][1] - draws
        policy.append(
            [
                name,
                int(selection.sum()),
                int(selection[a].sum()),
                int(selection[b].sum()),
                point,
                *np.quantile(draws, [0.025, 0.975]),
                values[PRIMARY][0] - point,
                *np.quantile(delta, [0.025, 0.975]),
            ]
        )
    error = []
    for name, v in methods.items():
        pd.testing.assert_frame_equal(v[KEY], primary[KEY])
        prediction = np.where(v.arm.eq("active"), v.active, v.placebo)
        loss = abs(y - prediction)
        error.append(
            [
                name,
                np.isfinite(y).sum(),
                np.nanmean(loss),
                np.nanmean(prediction - y),
                np.nanmean(loss[a]),
                np.nanmean(loss[b]),
            ]
        )
    return (
        pd.DataFrame(
            error, columns=["method", "n", "mae", "bias", "active_mae", "placebo_mae"]
        ),
        pd.DataFrame(
            policy,
            columns=[
                "rule",
                "selected",
                "selected_active_scored",
                "selected_placebo_scored",
                "value_vs_placebo",
                "lo",
                "hi",
                "primary_advantage",
                "adv_lo",
                "adv_hi",
            ],
        ),
    )


def evaluate(cache, write):
    d = load_visits(cache, followup=True)
    forecasts = pd.concat(
        [pd.read_csv(HERE / name) for name in ["forecasts.csv", "fresh.csv"]]
    )
    assert len(forecasts) == 19 * forecasts.method.nunique()
    assert set(forecasts.offer.unique()).issubset({0, 1})
    assert (
        d.recall56.dropna().between(0, 10).all()
        and d.learning56.dropna().between(0, 30).all()
    )
    mae, policies = scores(d, forecasts)
    for frame, name in [
        (mae, "errors"),
        (policies, "selection"),
        (randomized(d), "contrasts"),
        (sensitivity(d), "sensitivity"),
        (retention(d), "retention"),
    ]:
        output(frame, name + ".csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    evaluate(args.cache, args.write)
