"""Compare separately assessed cognitive endpoints with the serious-event coding."""

from pathlib import Path
import pandas as pd
from score import contrast

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    outcomes = pd.read_csv(ROOT / "cognition_source.csv")
    rows = [
        contrast(r.outcome, r.trial, r.active, r.active_n, r.control, r.control_n)
        for r in outcomes.itertuples()
    ]
    pd.DataFrame(rows).to_csv(ROOT / "cognition.csv", index=False, float_format="%.10g")
