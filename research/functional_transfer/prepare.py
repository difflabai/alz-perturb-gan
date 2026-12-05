"""Rebuild the frozen modeling inputs and separate outcome table from the source measurements."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent


def prepare():
    frame = pd.read_csv(ROOT / "markers.csv")
    frame["proxy"] = frame.map2
    frame["target"] = frame.synapsin
    frame["eligible"] = True
    if (
        not frame.point.is_unique
        or frame[["compound", "proxy", "target"]].isna().any().any()
    ):
        raise ValueError("incomplete or duplicated paired measurement")
    columns = ["compound", "point", "proxy", "target"]
    train = frame[frame.role == "development"]
    held = frame[frame.role == "reserved"]
    if set(train.compound) & set(held.compound):
        raise ValueError("a compound crosses the split")
    for filename, table in [
        ("development", train[columns]),
        ("reserved_inputs", held[columns[:3]]),
        ("reserved_outcomes", held[["compound", "point", "target", "eligible"]]),
    ]:
        table.to_csv(ROOT / (filename + ".csv"), index=False, float_format="%.8g")


if __name__ == "__main__":
    prepare()
