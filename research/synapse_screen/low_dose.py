"""Apply the frozen compound queues to lower concentrations while bounding missing labels."""

import argparse

import numpy as np
import pandas as pd

from source import HERE, KEYS, outcomes, save_table, source


def label(row):
    pair = row[["score_0.78", "score_3.13"]]
    if pair.max() >= 30:
        return "hit"
    if pair.isna().any():
        return "unknown"
    return "failed"


def audit():
    src = source()
    all_rows = outcomes(src.chemical.unique())
    wide = all_rows.pivot(
        index="chemical", columns="dose_uM", values="target_score"
    ).reindex(src.chemical.unique())
    wide = (
        wide[[0.78, 3.13, 12.5, 50]]
        .rename(columns=lambda dose: f"score_{dose:g}")
        .reset_index()
    )
    wide["low_result"] = wide.apply(label, axis=1)
    highs = wide[["score_12.5", "score_50"]]
    wide["any_high_failed"] = highs.lt(30).any(axis=1)
    wide["any_high_passed"] = highs.ge(30).any(axis=1)
    wide["high_measured"] = highs.notna().sum(axis=1)
    pred = pd.read_csv(HERE / "frozen_queues.csv", keep_default_na=False)
    pred = pred.query(
        "require_cell_count and (method!='particlegan' or (setting=='primary' and seed=='both' and step==3000 and mass==.05))"
    )
    df = pred.merge(wide, on="chemical").merge(
        all_rows[KEYS + ["target_score"]], on=KEYS, how="left", validate="many_to_one"
    )
    df["chosen_high_result"] = np.select(
        [df.target_score.isna(), df.target_score >= 30],
        ["unknown", "hit"],
        default="failed",
    )
    scores = []
    by_high = []
    for method, g in df.groupby("method"):
        for without_anchor in (False, True):
            panel = g[g.chemical != "Saracatinib (AZD0530)"] if without_anchor else g
            panel = panel.sort_values("rank")
            for slots in (5, 10):
                top = panel.head(slots)
                counts = top.low_result.value_counts()
                scores.append(
                    {
                        "method": method,
                        "exclude_anchor": without_anchor,
                        "slots": slots,
                        "assays": slots * 2,
                        "confirmed": counts.get("hit", 0),
                        "failed": counts.get("failed", 0),
                        "unknown": counts.get("unknown", 0),
                    }
                )
            for high, group in panel.groupby("chosen_high_result"):
                counts = group.low_result.value_counts()
                by_high.append(
                    {
                        "method": method,
                        "exclude_anchor": without_anchor,
                        "chosen_high": high,
                        "n": len(group),
                        "low_hit": counts.get("hit", 0),
                        "low_failed": counts.get("failed", 0),
                        "low_unknown": counts.get("unknown", 0),
                    }
                )
    return [
        (wide, "dose_series.csv"),
        (pd.DataFrame(scores), "low_queues.csv"),
        (pd.DataFrame(by_high), "high_to_low.csv"),
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    for table, name in audit():
        save_table(table, name, args.write)
