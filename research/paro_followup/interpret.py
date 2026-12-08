"""Check incomplete treatment follow-up, published instrument ranges, and early gains."""

import argparse
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from forecast_paro import PRIMARY, SIMPLE, weights_at_cutoff
from paro_data import ARMS, HERE, frame, save


def audit(cache, write):
    cols = [
        "Age",
        "MMSET1",
        "MMSET2",
        "MMSET3",
        "WEMT1",
        "WEMT2",
        "WEMT3",
        "UCLAT1",
        "UCLAT2",
        "UCLAT3",
    ]
    data = frame(cache, cols)
    records = []
    for group, code in ARMS.items():
        original = data[data.Group == code]
        valid_wem = (
            original[["WEMT1", "WEMT2", "WEMT3"]]
            .apply(lambda c: c.between(14, 70))
            .all(axis=1)
        )
        for name, d in [
            ("complete", original),
            ("recorded_age_65_plus", original[original.Age >= 65]),
            ("all_wellbeing_values_in_range", original[valid_wem]),
        ]:
            records.append(
                {
                    "group": group,
                    "sensitivity": name,
                    "n": len(d),
                    "week10_mmse_change": (d.MMSET3 - d.MMSET1).mean(),
                    "week10_decline_events": (d.MMSET3 <= d.MMSET2 - 2).sum(),
                    "week6_wellbeing_change": (d.WEMT2 - d.WEMT1).mean(),
                    "week10_wellbeing_change": (d.WEMT3 - d.WEMT1).mean(),
                    "week6_loneliness_change": (d.UCLAT2 - d.UCLAT1).mean(),
                    "week10_loneliness_change": (d.UCLAT3 - d.UCLAT1).mean(),
                }
            )
    save(pd.DataFrame(records), "sensitivity.csv", write)
    # The trial flow diagram assigns 60 per arm. Only the PARO arm lacks two records.
    paro, usual = (data[data.Group == code] for code in (1, 2))
    change = paro.MMSET3 - paro.MMSET1
    ref_change = (usual.MMSET3 - usual.MMSET1).mean()
    attrition = []
    for name, values, lo, hi, reference in [
        ("week10_mmse_change", change, -30, 30, ref_change),
        (
            "week10_gain_ge2",
            change >= 2,
            0,
            1,
            (usual.MMSET3 >= usual.MMSET1 + 2).mean(),
        ),
        (
            "week10_loss_ge2_vs_baseline",
            change <= -2,
            0,
            1,
            (usual.MMSET3 <= usual.MMSET1 - 2).mean(),
        ),
    ]:
        missing = 60 - len(paro)
        assert missing == 2 and len(usual) == 60
        low, high = [(values.sum() + missing * i) / 60 - reference for i in (lo, hi)]
        attrition.append(
            {
                "measure": name,
                "complete_contrast": values.mean() - reference,
                "min_randomized_contrast": low,
                "max_randomized_contrast": high,
            }
        )
    save(pd.DataFrame(attrition), "missing_bounds.csv", write)
    frozen = pd.read_csv(HERE / "forecasts.csv")
    costs = []
    for arm in ARMS:
        group = frozen[(frozen.source == arm) & (frozen.held == arm)]
        for method, scores in group.groupby("method", sort=False):
            if method not in [PRIMARY, *SIMPLE]:
                continue
            d = data.loc[scores.ID]
            events = (d.MMSET3 <= d.MMSET2 - 2).to_numpy()
            seq = [
                weights_at_cutoff(scores.rank_score, k) @ events
                for k in range(1, len(d) + 1)
            ]
            for frac in [0.8, 1.0]:
                slots = next(
                    k
                    for k, count in enumerate(seq, 1)
                    if count + 1e-9 >= frac * events.sum()
                )
                costs.append(
                    {
                        "arm": arm,
                        "method": method,
                        "target_fraction": frac,
                        "events": int(events.sum()),
                        "required_slots": slots,
                        "total_slots": len(d),
                    }
                )
    save(pd.DataFrame(costs), "review_workload.csv", write)
    fig, axes = plt.subplots(
        1, 2, figsize=(8.6, 4.5), sharex=True, sharey=True, layout="constrained"
    )
    for ax, (group, code), color in zip(
        axes, ARMS.items(), ("#166769", "#69488c"), strict=True
    ):
        d = data[data.Group == code]
        x, y = d.MMSET2 - d.MMSET1, d.MMSET3 - d.MMSET1
        pairs = pd.DataFrame({"x": x, "y": y}).value_counts().reset_index(name="n")
        ax.axhline(1.5, color="#766c64", lw=1, ls="--")
        ax.axvline(1.5, color="#766c64", lw=1, ls="--")
        ax.scatter(
            pairs.x,
            pairs.y,
            s=pairs.n * 18,
            c=color,
            alpha=0.73,
            edgecolors="white",
            linewidths=0.4,
        )
        ax.set_title(
            f"{'Group PARO' if group == 'paro' else 'Usual activities'} (n = {len(d)})"
        )
        ax.set_xlabel("Week 6 minus baseline (points)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Week 10 minus baseline (MMSE points)")
    fig.suptitle(
        "Cognitive gains at the end of sessions and one month later", fontsize=14
    )
    b = BytesIO()
    fig.savefig(b, format="png", dpi=150, metadata={"Software": "Matplotlib"})
    plt.close(fig)
    p = HERE / "early_and_late_gains.png"
    if write:
        p.write_bytes(b.getvalue())
    elif p.read_bytes() != b.getvalue():
        raise AssertionError("Figure differs from archived result")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    audit(a.cache, a.write)
