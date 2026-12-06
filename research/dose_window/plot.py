"""Plot the seven measured dose responses of the preselected case compounds."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from prepare import DESIGN, DOSES, ROOT


def main():
    data = pd.read_csv(ROOT / "case_curves.csv")
    alz = DESIGN["project"] == "alz"
    labels = {
        "alz": "Human cortical neurons, 48 hours",
        "osteo": "Osteosarcoma cell abundance",
        "copd": "A549 lung cell abundance",
    }
    fig, ax = plt.subplots(figsize=(7.2, 4.1), layout="constrained")
    for color, (key, group) in zip(
        ["#0072b2", "#b44700", "#227342", "#6b4696"],
        data.groupby("endpoint" if alz else "name", sort=True),
    ):
        ax.plot(
            group.dose_uM,
            group.observed,
            marker="o",
            ms=4.6,
            lw=1.8,
            label=key.capitalize(),
            color=color,
        )
    ax.axhline(
        DESIGN["threshold"], ls="--", lw=1.3, color="#555", label="Decision threshold"
    )
    ax.set_xscale("log")
    ax.set_xticks(DOSES, labels=[f"{x:.3g}" for x in DOSES])
    ax.set_xlabel("Nominal concentration (µM)")
    ax.set_ylabel(
        "Change from control (%)" if alz else "Abundance relative to vehicle (log₂)"
    )
    ax.set_title(
        ("Atorvastatin calcium · " if alz else "") + labels[DESIGN["project"]],
        loc="left",
        weight="bold",
        fontsize=13,
    )
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncols=3 if alz else 2)
    fig.savefig(ROOT / "case_curves.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
