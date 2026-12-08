"""Show the independent biochemical test beside the two-year cognitive outcomes."""

import argparse
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from source import ROOT, read


def plot():
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.6), layout="constrained")
    fc = next(
        r
        for r in read("forecast_errors.csv")
        if r["method"] == "primary"
        and r["updates"] == "3000"
        and r["repeat"] == "0"
        and r["seed"] == "mean"
    )
    points = [
        ("Observed in carriers", 0.19),
        ("Common effect forecast", 0.18),
        ("ParticleGAN forecast", float(fc["anchored_carrier"])),
    ]
    for i, (name, value) in enumerate(points):
        left.barh(i, value, color=["#205f54", "#67798c", "#a65b29"][i], height=0.58)
        left.text(value + 0.003, i, f"{value:.3f}", va="center", fontsize=10)
    left.set(
        yticks=range(3),
        yticklabels=[r[0] for r in points],
        xlim=(0, 0.223),
        xlabel="DHA minus placebo · change in CSF DHA/AA",
        title="Six-month brain-fluid exposure",
    )
    left.invert_yaxis()
    rows = [
        r
        for r in read("domain_contrasts.csv")
        if r["outcome"]
        in (
            "Total RBANS",
            "Immediate memory",
            "Delayed memory",
            "Attention",
            "Language",
            "Visuospatial",
        )
        and r["group"] == "all"
    ]
    for i, r in enumerate(rows):
        v = float(r["dha_minus_placebo"])
        lo, hi = (
            (-2.21, 2.39)
            if i == 0
            else (float(r["marginal_lower"]), float(r["marginal_upper"]))
        )
        right.errorbar(
            v,
            i,
            xerr=[[v - lo], [hi - v]],
            fmt="o",
            capsize=3,
            color="#205f54" if i == 0 else "#687787",
        )
    right.axvline(0, color="#555555", lw=1)
    right.set(
        yticks=range(len(rows)),
        yticklabels=[r["outcome"] for r in rows],
        xlabel="DHA minus placebo · RBANS index points",
        title="Two-year cognitive change",
    )
    right.invert_yaxis()
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    f = BytesIO()
    fig.savefig(f, format="png", dpi=150)
    plt.close(fig)
    return f.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    dest = ROOT / "dha_outcomes.png"
    data = plot()
    if p.parse_args().write:
        dest.write_bytes(data)
    else:
        assert dest.read_bytes() == data
