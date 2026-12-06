"""Reconstruct the range permitted by missing agitation assessments."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def assess(trial):
    a, n, c, m = (trial[key] for key in ("active", "active_n", "control", "control_n"))
    ma, mc = trial["active_missing"], trial["control_missing"]
    return {
        "trial": trial["trial"],
        "known_improvement_per_100": 100 * (a / n - c / m),
        "among_assessed_per_100": 100 * (a / (n - ma) - c / (m - mc)),
        "all_missing_improved_per_100": 100 * ((a + ma) / n - (c + mc) / m),
        "worst_completion_per_100": 100 * (a / n - (c + mc) / m),
        "best_completion_per_100": 100 * ((a + ma) / n - c / m),
    }


if __name__ == "__main__":
    trials = json.loads((ROOT / "missing_inputs.json").read_text())
    pd.DataFrame([assess(trial) for trial in trials]).to_csv(
        ROOT / "missing.csv", index=False, float_format="%.12g"
    )
