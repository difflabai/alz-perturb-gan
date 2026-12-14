"""Descriptive comparison across the six previously scored donor evaluations."""

import argparse
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CASES = [
    "Cortical neurons",
    "Bronchial basal cells",
    "Alveolar type 2 cells",
    "Alveolar type 2 cells",
    "Osteoclast maturation",
    "Osteoclast maturation",
]
EVAL = ["Held out", "Held out", "Held out", "GSE171541", "Held out", "GSE225974"]
METRICS = ["contrast_error", "energy"]


def collect(lung, bone):
    copd = lung / "research/treatment"
    tables = [
        HERE,
        copd / "basal",
        copd / "current_v17",
        copd / "current_v17",
        bone / "research/treatment/current_v17",
        bone / "research/treatment/current_v17",
    ]
    data = []
    for setting, dataset, folder in zip(CASES, EVAL, tables, strict=True):
        pop = "held_out" if dataset == "Held out" else dataset
        file = folder / "independent_tests.csv"
        sha = hashlib.sha256(file.read_bytes()).hexdigest()
        x = pd.read_csv(file)
        for metric in METRICS:
            z = x.loc[(x.cohort == pop) & (x.metric == metric)].set_index(
                "baseline", verify_integrity=True
            )
            assert (
                set(z.index) == {"pooled", "empirical", "alternating"}
                and z.separate.nunique() == 1
            )
            emp = z.at["empirical", "reference"]
            separate = z.at["empirical", "separate"]
            np.testing.assert_allclose(
                z.reference - z.separate, z.reduction, atol=2.0e-8
            )
            data.append(
                {
                    "setting": setting,
                    "evaluation": dataset,
                    "metric": metric,
                    "folds": z.at["empirical", "folds"],
                    "pooled": z.at["pooled", "reference"],
                    "empirical": emp,
                    "alternating": z.at["alternating", "reference"],
                    "separate": separate,
                    "change_pct": 100 * (separate / emp - 1),
                    "folds_better": z.at["empirical", "wins"],
                    "source_sha256": sha,
                }
            )
    return pd.DataFrame(data)


def control():
    a = pd.concat([pd.read_csv(HERE / f"balance_{seed}.csv") for seed in (22, 251)])
    x = a.loc[(a.test == "shift") & (a.updates == 3000)]
    assert set(x.expected) == {2} and len(x) == 4
    return {method: tuple(g["size"]) for method, g in x.groupby("mode")}


def chart(data):
    navy = "#10273D"
    green = "#066754"
    rust = "#AC4225"
    gray = "#495F70"
    rule = "#CCD6D9"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig = plt.figure(figsize=(11, 7.4), facecolor="white")

    def label(x, y, t, size=11, c=navy, bold=False, **opt):
        fig.text(
            x,
            y,
            t,
            color=c,
            weight="bold" if bold else "normal",
            size=size,
            va="center",
            **opt,
        )

    def line(x1, x2, y):
        fig.add_artist(
            plt.Line2D(
                [x1, x2], [y, y], color=rule, linewidth=0.65, transform=fig.transFigure
            )
        )

    label(
        0.04,
        0.953,
        "DIFFLAB     /     PARTICLEGAN  0.18.0     /     UNIFIED V17",
        9,
        green,
        True,
    )
    label(0.96, 0.953, "12 DEC 2026", 9, gray, True, ha="right")
    label(
        0.04,
        0.88,
        "Recovering the training gap did not predict transfer",
        19,
        navy,
        True,
    )
    label(
        0.04,
        0.823,
        "Separate fits beat the empirical baseline on both measures in 0 of 6 evaluations.",
        12,
    )
    line(0.04, 0.96, 0.782)
    label(0.04, 0.735, "Known gap of 2", 12, navy, True)
    label(0.04, 0.69, "Synthetic control", 10, gray)
    for x, kind, description in [
        (0.315, "alternating", "Alternating batches"),
        (0.657, "separate", "Separate fits"),
    ]:
        a, b = control()[kind]
        label(x, 0.735, f"{a:.3f}  /  {b:.3f}", 14, navy, True)
        label(x, 0.687, description + "  ·  two seeds", 10, gray)
    line(0.04, 0.96, 0.646)
    label(0.04, 0.599, "Evaluation", 11, navy, True)
    label(0.04, 0.558, "New donors", 10, gray)
    for i, (name, source) in enumerate(zip(CASES, EVAL, strict=True)):
        y = 0.489 - i * 0.061
        label(0.04, y, name, 10, navy, True)
        label(0.347, y, source, 9, gray, ha="right")
        if i < 5:
            line(0.04, 0.96, y - 0.0305)
    for metric, left, title, limits, ticks in [
        ("contrast_error", 0.383, "Group difference error", (-5, 32), [-5, 0, 15, 30]),
        ("energy", 0.715, "Energy score", (-5, 12), [-5, 0, 5, 10]),
    ]:
        label(left, 0.599, title, 11, navy, True)
        label(left, 0.558, "Change vs. empirical", 10, gray)
        ax = fig.add_axes(
            [left, 0.153, 0.205 if metric == "contrast_error" else 0.171, 0.366],
            facecolor="none",
        )
        ax.set(xlim=limits, ylim=(5.5, -0.5), yticks=[], xticks=ticks)
        ax.spines[:].set_visible(False)
        ax.axvline(0, color=gray, lw=0.88)
        ax.tick_params(length=0, pad=6, colors=gray, labelsize=8)
        ax.set_xticklabels([f"{t}%" for t in ticks])
        values = data.loc[data.metric == metric, "change_pct"].to_numpy()
        for i, v in enumerate(values):
            color = green if v < 0 else rust
            ax.plot([0, v], [i, i], lw=3, color=color, alpha=0.72)
            ax.scatter([v], [i], color=color, s=37, zorder=3)
            label(
                0.658 if metric == "contrast_error" else 0.958,
                0.489 - i * 0.061,
                f"{v:+.1f}%",
                10,
                color,
                True,
                ha="right",
            )
    line(0.04, 0.96, 0.098)
    label(
        0.04,
        0.065,
        "Lower is better for both measures. Dots compare separate fits with the observed training groups.",
        9,
        gray,
    )
    label(
        0.04,
        0.033,
        "Each row averages folds. Reused donors make these evaluations dependent. No treatment effect is measured.",
        9,
        gray,
    )
    fig.savefig(HERE / "transfer.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lung", type=Path)
    p.add_argument("bone", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    frame = collect(args.lung, args.bone)
    assert all(len(g) == 2 for g in control().values())
    target = HERE / "transfer.csv"
    if args.write:
        frame.to_csv(target, index=False, float_format="%.10g")
        chart(frame)
    pd.testing.assert_frame_equal(pd.read_csv(target), frame, rtol=1e-7, atol=1e-8)
    x = frame.pivot(
        index=["setting", "evaluation"], columns="metric", values="change_pct"
    )
    print(x.round(2).to_string())
    print("Both lower:", (x < 0).all(axis=1).sum())
