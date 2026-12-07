"""Plot the two progression readouts and the common tolerability outcome."""

import argparse
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
reports = json.loads((ROOT / "evidence.json").read_text())["mci"]
summary = json.loads((ROOT / "results.json").read_text())["studies"]
fig, (left, right) = plt.subplots(1, 2, figsize=(9.3, 3.0), layout="constrained")
colors = ["#117566", "#b05b23"]
y = np.array([1, 0])
left.axvline(0, color="#98a3a2", linewidth=1)
for i, (r, s) in enumerate(zip(reports, summary, strict=True)):
    d = s["active_minus_placebo_pp"]
    lo, hi = s["newcombe_95_pp"]
    left.plot([lo, hi], [y[i] + 0.09] * 2, color=colors[0], lw=2)
    left.scatter(
        d,
        y[i] + 0.09,
        color=colors[0],
        label="Documented diagnoses (95% CI)" if i == 0 else None,
    )
    left.scatter(
        s["published_24m_difference_pp"],
        y[i] - 0.09,
        color=colors[1],
        marker="D",
        label="Published 24-month estimate" if i == 0 else None,
    )
    g, p = r["withdrawals_ae_percent"]
    right.plot([p, g], [y[i]] * 2, color="#abb8b7", lw=2)
    for j, (name, x) in enumerate([("Galantamine", g), ("Placebo", p)]):
        right.scatter(
            x,
            y[i],
            color=colors[j],
            marker=["o", "s"][j],
            label=name if i == 0 else None,
        )
        right.text(x, y[i] + 0.14, f"{x}%", ha="center", fontsize=9)
for ax in (left, right):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set(yticks=y, yticklabels=["Study 1", "Study 2"], ylim=(-0.4, 1.45))
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.30), frameon=False, fontsize=8)
left.set(
    title="Progression to dementia",
    xlabel="Galantamine minus placebo per 100",
    xlim=(-11, 7),
)
right.set(
    title="Stopped because of adverse events",
    xlabel="Participants per 100",
    xlim=(0, 27),
)
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=150)
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--write", action="store_true")
path = ROOT / "progression.png"
if p.parse_args().write:
    path.write_bytes(buf.getvalue())
else:
    assert path.read_bytes() == buf.getvalue()
