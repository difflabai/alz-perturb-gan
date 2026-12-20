"""Positive and shuffle controls for proposal training and the fixed-capacity objective."""

import argparse

import numpy as np
import pandas as pd

import family_metrics as fm
import retest_fit as f
from retest_fit import BANK, K, P, save


def sample():
    rng = np.random.default_rng(20261220)
    # Eight new artificial series, with 20 threshold hits in 200 rows each.
    x = rng.uniform(size=(8, 200, 16))
    signal = x[:, :, [0, 4, 9]].mean(2)
    hits = signal >= np.sort(signal, axis=1)[:, [-20]]
    y = hits.copy()
    for a in y:
        rng.shuffle(a)
    t = pd.DataFrame(
        {
            "key": [f"x{n:05d}" for n in range(1600)],
            "family": np.arange(1600),
            "fold": np.repeat(np.arange(8), 200),
        }
    )
    return t, x.reshape(-1, 16), signal.ravel(), hits.ravel(), y.ravel()


def run(refit, check):
    t, x, signal, truth, shuffle = sample()
    summary = []
    diagnostics = []
    for mode, labels in [("Known signal", truth), ("Shuffled training", shuffle)]:
        key = "synthetic-" + mode.split()[0].lower()
        # Use a separate archive so the locked experimental proposals are immutable.
        directory = P / "simulation"
        old = f.P
        try:
            f.P = directory
            params, diag = f.train(
                t.iloc[:800],
                x[:800],
                labels[:800],
                x[800:],
                f.PRIMARY,
                key,
                refit,
                check,
            )
        finally:
            f.P = old
        u = t.iloc[800:].reset_index(drop=True)
        y = truth[800:]
        x0 = x[800:]
        scores = x0 @ params.T
        q = pd.DataFrame(scores, columns=BANK)
        q["Oracle"] = signal[800:]
        q["Null"] = np.zeros(len(q))
        _, v, _, _ = fm.fixed(u, q.to_numpy(), signal[800:], y, list(q), K)
        z = v.set_index("rule")
        if (
            z.at["Oracle", "hits"] != 20
            or z.at["Oracle", "correct"] != 1
            or z.at["Null", "correct"] != 0.5
        ):
            raise ValueError("Artificial benchmark failed")
        summary.append(v.assign(task=mode))
        diagnostics.append(diag.assign(task=mode))
    merged = pd.concat(summary, ignore_index=True)
    save("synthetic.csv", merged, check)
    save("synthetic_runs.csv", pd.concat(diagnostics, ignore_index=True), check)
    print(
        merged[merged.rule.isin([f.PG, f.FORCED, f.BASE, "Oracle", "Null"])][
            ["task", "rule", "hits", "correct"]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--refit", action="store_true")
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
