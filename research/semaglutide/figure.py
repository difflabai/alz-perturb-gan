"""Display late functional estimates with their intervals and observed denominators."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
r = json.loads((ROOT / "results.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharex=True, layout="constrained")
colors = {"evoke": "#165D78", "plus": "#A4471F"}
for ax, (week, sources) in zip(
    axes, [(130, ["ctad", "lancet"]), (156, ["registry", "lancet"])], strict=True
):
    ax.axvline(0, color="0.55", lw=1)
    rows = []
    for source in sources:
        for trial in ("evoke", "plus"):
            d = (
                r["registry_week156"]["adl"][trial]
                if source == "registry"
                else r["late_function"][source]["visits"][trial + "-" + str(week)]
            )
            y = 3 - len(rows)
            val = d["difference"]
            lo, hi = d["ci"]
            ax.errorbar(
                [val],
                [y],
                xerr=[[val - lo], [hi - val]],
                fmt="o",
                color=colors[trial],
                capsize=3,
            )
            label = {
                "ctad": "Conference",
                "lancet": "On treatment",
                "registry": "Registry",
            }[source]
            rows.append(
                f"{label} · {'EVOKE' if trial == 'evoke' else 'EVOKE+'}\n{d['n'][0]} / {d['n'][1]}"
            )
    ax.set_yticks([3, 2, 1, 0], rows, fontsize=9)
    ax.set_title(f"Week {week}", loc="left", weight="bold")
    ax.grid(axis="x", alpha=0.15)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_ylim(-0.5, 3.5)
    ax.set_xlim(-2.2, 3.8)
    ax.tick_params(axis="y", length=0)
fig.suptitle(
    "Change in daily function with semaglutide versus placebo",
    weight="bold",
    fontsize=14,
)
fig.supxlabel(
    "ADCS-ADL-MCI points and 95% CI · positive values favor semaglutide", fontsize=10
)
fig.savefig(ROOT / "function.png", dpi=155)
