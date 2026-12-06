"""Summarize observed trial counts with Newcombe intervals for independent proportions."""

from math import hypot

from scipy.stats import binomtest

from score import read, write


def main():
    rows = []
    for row in read("clinical_counts.csv"):
        a, n, b, m = (
            int(row[k])
            for k in (
                "active_events",
                "active_total",
                "control_events",
                "control_total",
            )
        )
        active, control = a / n, b / m
        la, ua = binomtest(a, n).proportion_ci(method="wilson")
        lb, ub = binomtest(b, m).proportion_ci(method="wilson")
        difference = active - control
        rows.append(
            dict(
                trial=row["trial"],
                endpoint=row["endpoint"],
                active_per_1000=1000 * active,
                control_per_1000=1000 * control,
                difference_per_1000=1000 * difference,
                lower95=1000 * (difference - hypot(active - la, ub - control)),
                upper95=1000 * (difference + hypot(ua - active, control - lb)),
            )
        )
    write("clinical_effects.csv", rows)


if __name__ == "__main__":
    main()
