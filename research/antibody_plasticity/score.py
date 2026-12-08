"""Test the frozen Br.1 forecasts against the reserved Br.4 experiment."""

import argparse

import numpy as np
import pandas as pd
from forecast import contrasts, distributions
from source import HERE, MOLECULES, table


def crps(sample, observed):
    """CRPS of a finite, equally weighted empirical distribution."""
    s = np.sort(sample)
    n = len(s)
    spread = np.sum((2 * np.arange(1, n + 1) - n - 1) * s) / (n * n)
    return np.abs(s[:, None] - observed[None, :]).mean() - spread


def score(write):
    target = pd.read_csv(HERE / "Br4_markers.csv", dtype={"arm": str})
    bars = pd.read_csv(HERE / "Br4_bars.csv", dtype={"arm": str})
    index = bars.set_index(["antibody", "arm"])
    predictions = pd.read_csv(HERE / "forecasts.csv", dtype={"arm": str, "seed": str})
    rows = []
    for ab, arm, method, seed, step, sample in distributions():
        y = target[(target.antibody == ab) & (target.arm == arm)].fepsp.to_numpy()
        baseline = index.loc[(ab, arm)]
        frozen = predictions[
            (predictions.antibody == ab)
            & (predictions.arm == arm)
            & (predictions.method == method)
            & (predictions.seed == seed)
            & (predictions.updates == step)
        ].iloc[0]
        assert np.isclose(sample.mean(), frozen["mean"], rtol=1e-8)
        rows.append(
            (
                ab,
                arm,
                method,
                seed,
                step,
                len(y),
                sample.mean(),
                y.mean(),
                baseline.bar,
                abs(sample.mean() - y.mean()),
                abs(sample.mean() - baseline.bar),
                crps(sample, y),
            )
        )
    for v in predictions[predictions.method == "drawn_bar"].itertuples():
        ref = index.loc[(v.antibody, v.arm)]
        rows.append(
            (
                v.antibody,
                v.arm,
                v.method,
                v.seed,
                0,
                ref.rendered_n,
                v.mean,
                ref.marker_mean,
                ref.bar,
                abs(v.mean - ref.marker_mean),
                abs(v.mean - ref.bar),
                np.nan,
            )
        )
    detail = pd.DataFrame(
        rows,
        columns=[
            "antibody",
            "arm",
            "method",
            "seed",
            "updates",
            "n",
            "forecast",
            "observed_markers",
            "observed_bar",
            "marker_error",
            "bar_error",
            "crps",
        ],
    )
    active = detail[detail.antibody.isin(MOLECULES[:3]) & detail.arm.isin(["3", "5"])]
    grouped = (
        active.groupby(["method", "seed", "updates"])[
            ["marker_error", "bar_error", "crps"]
        ]
        .mean()
        .reset_index()
    )
    table(detail, "arm_scores.csv", write)
    table(grouped, "model_scores.csv", write)
    measured = []
    for col in ["bar", "marker_mean"]:
        m = bars.rename(columns={col: "mean"}).assign(
            method=col, seed="observed", updates=0
        )
        measured.append(contrasts(m))
    observed = pd.concat(measured)
    table(observed, "observed_doses.csv", write)
    frac = pd.read_csv(HERE / "dose_forecasts.csv", dtype={"seed": str})
    ranking = []
    actives = list(MOLECULES[:3])
    for field, view in observed.groupby("method"):
        target_rescue = view.set_index("antibody").loc[actives]
        for (method, seed, step), predicted in frac.groupby(
            ["method", "seed", "updates"]
        ):
            estimates = predicted.set_index("antibody").loc[actives]
            for concentration in [3, 5]:
                col = f"restore_{concentration}"
                pick = estimates[col].idxmax()
                best = target_rescue[col].idxmax()
                ranking.append(
                    (
                        field,
                        method,
                        seed,
                        step,
                        concentration,
                        ",".join(estimates[col].sort_values(ascending=False).index),
                        ",".join(target_rescue[col].sort_values(ascending=False).index),
                        pick == best,
                        target_rescue.loc[best, col] - target_rescue.loc[pick, col],
                    )
                )
    table(
        pd.DataFrame(
            ranking,
            columns=[
                "target_readout",
                "method",
                "seed",
                "updates",
                "concentration",
                "forecast_order",
                "observed_order",
                "top_match",
                "lost_fraction_of_control_gap",
            ],
        ),
        "antibody_ranks.csv",
        write,
    )
    decisions = []
    for field, ref in observed.groupby("method"):
        ref = ref[ref.antibody.isin(MOLECULES[:3])].set_index("antibody")
        for (method, seed, step), g in frac.groupby(["method", "seed", "updates"]):
            g = g.set_index("antibody").loc[ref.index]
            for low in [0.4, 0.5, 0.6]:
                for gain in [0.1, 0.15, 0.2]:
                    drop = (g.control_gap > 0) & (g.restore_3 >= low) & (g.added < gain)
                    safe = (
                        (ref.control_gap > 0)
                        & (ref.restore_3 >= low)
                        & (ref.added < gain)
                    )
                    decisions.append(
                        (
                            field,
                            method,
                            seed,
                            step,
                            low,
                            gain,
                            ",".join(g.index[drop]),
                            int(drop.sum()),
                            int((drop & ~safe).sum()),
                            int((~drop & safe).sum()),
                            ",".join(ref.index[safe]),
                        )
                    )
        for low in [0.4, 0.5, 0.6]:
            for gain in [0.1, 0.15, 0.2]:
                safe = (
                    (ref.control_gap > 0) & (ref.restore_3 >= low) & (ref.added < gain)
                )
                decisions.append(
                    (
                        field,
                        "measure_both",
                        "fixed",
                        0,
                        low,
                        gain,
                        "",
                        0,
                        0,
                        int(safe.sum()),
                        ",".join(ref.index[safe]),
                    )
                )
    table(
        pd.DataFrame(
            decisions,
            columns=[
                "target_readout",
                "method",
                "seed",
                "updates",
                "minimum_rescue",
                "maximum_gain",
                "omissions",
                "n_omit",
                "wrong_omissions",
                "missed_savings",
                "observed_omittable",
            ],
        ),
        "dose_decisions.csv",
        write,
    )

    # Control values are resampled once per block and reused at both doses.
    uncertainty = []
    rng = np.random.default_rng(217)
    for donor in ["Br1", "Br4"]:
        df = pd.read_csv(HERE / (donor + "_markers.csv"), dtype={"arm": str})
        for ab in MOLECULES[:3]:
            groups = {}
            for arm, sub in df[df.antibody == ab].groupby("arm"):
                y = sub.fepsp.to_numpy()
                groups[arm] = rng.choice(y, size=(10000, len(y))).mean(axis=1)
            gap = groups["vehicle"] - groups["challenge"]
            ok = gap > 0
            lo = (groups["3"][ok] - groups["challenge"][ok]) / gap[ok]
            hi = (groups["5"][ok] - groups["challenge"][ok]) / gap[ok]
            for name, values in [
                ("restore_3", lo),
                ("restore_5", hi),
                ("added", hi - lo),
            ]:
                uncertainty.append(
                    (
                        donor,
                        ab,
                        name,
                        ok.mean(),
                        *np.quantile(values, [0.025, 0.5, 0.975]),
                        ((lo >= 0.5) & (hi - lo < 0.15)).sum() / len(ok),
                    )
                )
    table(
        pd.DataFrame(
            uncertainty,
            columns=[
                "donor",
                "antibody",
                "contrast",
                "positive_control_gap_fraction",
                "q025",
                "median",
                "q975",
                "omit_frequency",
            ],
        ),
        "uncertainty.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    score(p.parse_args().write)
