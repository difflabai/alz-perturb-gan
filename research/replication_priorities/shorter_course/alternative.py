"""Apply the unchanged source forecasts to a related follow-up analysis."""

import argparse

from forecast import HERE, fmt, predict, read, table


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    (row,) = read(HERE / "alternative.csv")
    anchor = float(row["continued_estimate"])
    observed = float(row["reduced_estimate"])
    if not 0 < anchor < 1 or not 0 <= observed <= 1:
        raise ValueError("Invalid reported risk")
    rows = [
        [name, fmt(anchor), fmt(p), fmt(observed), fmt(100 * abs(p - observed))]
        for name, p in predict(anchor).items()
    ]
    table(
        HERE / "alternative_scores.csv",
        [
            "method",
            "continued_anchor",
            "forecast_reduced",
            "observed_reduced",
            "absolute_error_pp",
        ],
        rows,
        args.write,
    )


if __name__ == "__main__":
    main()
