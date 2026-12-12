"""Two public data notes. Endpoints and cohorts remain separate."""

import argparse
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from lock import HERE

INK = "#112D40"
TEAL = "#006B69"
WARM = "#AD471A"
SUB = "#435C6A"
BG = "#EFF5F6"
RULE = "#CFDDE1"


def page(tag, title, sub):
    f = plt.figure(figsize=(11.2, 6.4), dpi=144, facecolor="white")

    def label(x, y, s, size=10, c=INK, bold=False, **opts):
        f.text(
            x,
            y,
            s,
            fontsize=size,
            color=c,
            fontweight="bold" if bold else "normal",
            va="center",
            **opts,
        )

    label(0.043, 0.949, "ALZHEIMER’S     /     " + tag, 9, TEAL, True)
    label(0.043, 0.893, title, 18.4, INK, True)
    label(0.043, 0.837, sub, 10.9, SUB)
    return f, label


def style(a):
    for s in a.spines.values():
        s.set_visible(False)
    a.tick_params(axis="both", length=0, pad=7, labelsize=9, colors=SUB)
    a.set_axisbelow(True)


def protein():
    f, t = page(
        "HUMAN 3D CULTURES     /     LOSMAPIMOD",
        "One neuronal score moves closer to control. Does the rest?",
        "Three untreated disease cultures, three treated cultures and three untreated controls. No clinical outcomes.",
    )
    raw = pd.read_csv(HERE / "age_checks.csv")
    picked = raw[(raw.model == "matched") & (raw.genes == 1412)].set_index(
        "normalization"
    )
    wide = (
        pd.read_csv(HERE / "distance.csv")
        .query("peptide=='5AA'")
        .set_index("normalization")
    )
    t(0.045, 0.747, "01    One direction from human brain RNA", 12, INK, True)
    t(0.543, 0.747, "02    Overall protein profile", 12, INK, True)
    t(0.045, 0.698, "Reduction in the projected gap on 1,412 proteins", 9.8, SUB)
    t(0.543, 0.698, "Reduction in squared distance across 1,646 proteins", 9.8, SUB)
    for j, values in enumerate([picked.normalized_treatment, wide.reduction]):
        a = f.add_axes([0.146 + 0.489 * j, 0.397, 0.31, 0.245])
        style(a)
        a.set_xlim(-17, 105)
        a.set_ylim(-0.5, 1.5)
        a.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
        a.set_yticks([1, 0], ["Median", "Quantile"])
        a.grid(axis="x", color=RULE, linewidth=0.8)
        a.axvline(0, color=SUB, lw=1)
        for y, key in enumerate(["quantile", "median"]):
            z = values[key] * 100
            col = TEAL if z > 0 else WARM
            a.barh(y, z, height=0.46, color=col)
            a.text(
                max(0, z) + 2.2,
                y,
                f"{z:+.1f}%".replace("-", "−"),
                ha="left",
                va="center",
                fontsize=10,
                color=col,
                weight="bold",
            )
    t(
        0.044,
        0.299,
        "The neuronal weights came from 290 cases and 184 controls aged 60 or older, balanced by age band and sex.",
        10.3,
    )
    t(
        0.044,
        0.252,
        "The two panels measure different quantities. The overall result changes sign when normalization changes.",
        10.3,
    )
    t(
        0.044,
        0.18,
        "Independent replication would need an exposure people could reach and a test of neuronal function.",
        10.7,
        TEAL,
        True,
    )
    t(
        0.044,
        0.087,
        "DiffLab    /    Secondary analysis of Neuron, Table S8 and PsychAD    /    doi.org/10.1016/j.neuron.2024.10.029",
        8.7,
        SUB,
    )
    t(
        0.044,
        0.049,
        "Exploratory comparison. Culture replicates do not increase the number of human donors. The neuronal score uses direct RNA means.",
        8.3,
        SUB,
    )
    return f


def cytokines():
    f, t = page(
        "STUDY 303     /     NEFLAMAPIMOD",
        "Exposure tracked IL-8 more reliably than IL-6",
        "Seven participants with paired spinal fluid measurements. Each prediction leaves that participant out.",
    )
    x = pd.read_csv(HERE / "cytokine_plot.csv")
    perf = pd.read_csv(HERE / "cytokine_performance.csv")
    t(0.045, 0.752, "Change in spinal fluid marker from baseline (%)", 10, INK, True)
    t(0.603, 0.752, "●   Observed", 10, TEAL, True)
    t(0.741, 0.752, "◆   Held-out prediction", 10, WARM, True)
    for j, m in enumerate(["IL-8", "IL-6"]):
        a = f.add_axes([0.103 + 0.49 * j, 0.35, 0.348, 0.288])
        style(a)
        z = x[x.outcome == m]
        q = z.trough_ng_ml.to_numpy()
        a.grid(axis="y", color=RULE, lw=0.8)
        a.axhline(0, color=SUB, lw=0.8)
        a.set_xlim(2.4, 8.5)
        a.set_ylim(-117, 450)
        a.set_yticks([-100, 0, 100, 200, 300, 400])
        a.set_xticks([3, 4, 5, 6, 7, 8])
        a.vlines(q, z.change_pct, z.monotone, color="#91ABB5", linewidth=1.4)
        a.scatter(q, z.change_pct, marker="o", s=47, color=TEAL, zorder=4)
        a.scatter(q, z.monotone, marker="D", s=33, color=WARM, zorder=5)
        r = perf[perf.outcome.eq(m) & perf.method.eq("monotone")].iloc[0]
        t(
            0.071 + 0.49 * j,
            0.68,
            f"{m}    /    {r.gain:.0%} lower squared error than the mean",
            10.6,
            INK,
            True,
        )
        t(
            0.278 + 0.49 * j,
            0.255,
            f"Still better after {r.positive_omit} of 7 individual omissions",
            9.8,
            TEAL if j == 0 else WARM,
            True,
            ha="center",
        )
    t(0.5, 0.192, "Pre-dose plasma neflamapimod (ng/mL)", 10, SUB, ha="center")
    t(
        0.044,
        0.115,
        "This uncontrolled analysis cannot establish improved memory or support a dosing decision.",
        11,
        INK,
        True,
    )
    t(
        0.044,
        0.046,
        "DiffLab    /    Monotone regression, same scale in both panels    /    Digitized from Cells, Figure 2    /    doi.org/10.3390/cells15191803",
        8.5,
        SUB,
    )
    return f


def save(fig, name, write):
    stream = io.BytesIO()
    fig.savefig(stream, format="png", metadata={"Software": "DiffLab"})
    path = HERE / name
    if write:
        path.write_bytes(stream.getvalue())
    else:
        assert path.read_bytes() == stream.getvalue()
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    save(protein(), "response.png", args.write)
    save(cytokines(), "cytokines.png", args.write)
