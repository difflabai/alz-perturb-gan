"""Verify forecasts made before trial results and compare with a matching readout."""

import argparse
import csv
import hashlib
import io
from decimal import Decimal, InvalidOperation
from pathlib import Path

HERE = Path(__file__).resolve().parent


REGISTRATION = "NCT07589595"
CONTRAST = "Donanemab vs placebo"
UNIT = "CDR-SB points of decline averted at week 52"
IS_RATIO = False


def model_table():
    path = HERE.parent / "inputs/forecasts.csv"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "2d7402f7db6fce89084e9bcab2c3d18e6aceb86b1f4d833cca124089dea1fbf9"
    ):
        raise ValueError("Frozen source forecast table changed")
    with path.open(newline="") as stream:
        (selected,) = [
            row for row in csv.DictReader(stream) if row["drug"] == "Donanemab"
        ]
    return selected


def forecast():
    model = model_table()
    estimates = {
        key: float(model[key]) * 52 / 78
        for key in (
            "no_effect",
            "anchor",
            "gaussian",
            "empirical",
            "primary",
            "challenger",
        )
    }
    # Combined population of TRAILBLAZER-ALZ 2, adjusted placebo minus active at week 76.
    estimates["TRAILBLAZER-ALZ 2"] = 0.70 * 52 / 76
    return estimates


def render(estimates):
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["registration", "contrast", "method", "estimate", "unit"])
    for method, estimate in estimates.items():
        writer.writerow([REGISTRATION, CONTRAST, method, f"{estimate:.10f}", UNIT])
    return out.getvalue()


def decimal_value(raw):
    try:
        return Decimal(raw)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("expected a numeric estimate") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--estimate", type=decimal_value, help="Published effect in the frozen units"
    )
    parser.add_argument(
        "--interval",
        nargs=2,
        type=decimal_value,
        metavar=("LOW", "HIGH"),
        help="Published interval in the same units",
    )
    parser.add_argument(
        "--resolution",
        type=decimal_value,
        help="Rounding increment of the published estimate, such as 0.01",
    )
    args = parser.parse_args()
    estimates = forecast()
    if (HERE / "forecasts.csv").read_bytes() != render(estimates).encode():
        raise ValueError("Saved predictions differ from the frozen source inputs")
    if args.estimate is None:
        if args.interval is not None or args.resolution is not None:
            parser.error("--interval and --resolution require --estimate")
        print(f"Verified {len(estimates)} forecasts for {REGISTRATION}.")
        return
    # Score exactly the decimal precision committed in forecasts.csv.
    estimates = {k: Decimal(f"{v:.10f}") for k, v in estimates.items()}
    observed = args.estimate
    boundaries = args.interval or []
    if any(not x.is_finite() for x in [observed, *boundaries]):
        parser.error("Estimates and interval endpoints must be finite")
    if IS_RATIO and min([observed, *boundaries]) < 0:
        parser.error("Ratios must be nonnegative")
    if boundaries and not boundaries[0] <= observed <= boundaries[1]:
        parser.error("The interval must contain the estimate")

    resolution = args.resolution
    if resolution is not None and (not resolution.is_finite() or resolution <= 0):
        parser.error("Rounding increment must be finite and positive")

    references = [v for k, v in estimates.items() if k not in {"primary", "challenger"}]

    def closer_than_references(truth):
        return all(
            abs(estimates["primary"] - truth) < abs(ref - truth) for ref in references
        )

    for method, value in estimates.items():
        print(f"{method}: absolute error {abs(value - observed):.8f}")
    print(
        "Primary closer than every reference at the estimate:",
        closer_than_references(observed),
    )
    if resolution is not None:
        low = observed - resolution / 2
        if IS_RATIO:
            low = max(Decimal(0), low)
        print(
            "Primary closer throughout the rounding range:",
            closer_than_references(low)
            and closer_than_references(observed + resolution / 2),
        )
    if boundaries:
        # For two fixed predictions the closest changes at their midpoint only.
        print(
            "Primary closer throughout the interval:",
            all(closer_than_references(x) for x in boundaries),
        )


if __name__ == "__main__":
    main()
