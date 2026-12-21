"""Attach the measured second outcome to frozen forecasts. No model selection."""

import argparse
import math
from pathlib import Path
from statistics import NormalDist

from iteration_scope import local_imports, require_local

with local_imports():
    import outside_design as d
    import outside_fit as fit
    from outside_search import OUT, STUDY, rows, save
require_local(fit, d)


def risks(events, n, control, n0):
    def interval(y, n):
        if not (0 <= y <= n and n > 0 and y == int(y) and n == int(n)):
            raise ValueError("Need people, not event rates")
        z = NormalDist().inv_cdf(0.975)
        p = y / n
        center = (y + z * z / 2) / (n + z * z)
        span = z * math.sqrt(n * p * (1 - p) + z * z / 4) / (n + z * z)
        return p, center - span, center + span

    p, a, b = interval(events, n)
    q, c, e = interval(control, n0)
    delta = p - q
    return {
        "difference": 100 * delta,
        "difference_lower": 100 * (delta - math.hypot(p - a, e - q)),
        "difference_upper": 100 * (delta + math.hypot(b - p, q - c)),
    }


def fracture(r):
    a, b = r["left_value"], r["right_value"]
    n, m = r["left_n"], r["right_n"]
    delta = risks(a, n, b, m)
    if a + b == 0 or a + b == n + m:
        raise ValueError("No contrast")
    adj = 0.5 if min(a, b, n - a, m - b) == 0 else 0
    odds = (a + adj) * (m - b + adj) / ((n - a + adj) * (b + adj))
    return {"correction": adj, "odds_ratio": odds, "scaled": -math.log(odds), **delta}


def attach(folder, check):
    fit.locked()
    d.frozen(folder)
    predictors = rows(d.FEATURES)
    output = []
    for (r, _), x in zip(d.splits(), predictors, strict=True):
        z = d.readout(folder, r, "y")
        if x["trial"] != z["trial"] or any(x[k] != z[k] for k in ["left", "right"]):
            raise ValueError("Different trial or treatment arms: " + r["trial"])
        if STUDY == "osteo":
            if z["unit"].lower() != "participants":
                raise ValueError("Require participant counts")
            z.update(fracture(z))
        output.append(z)
    save(OUT / "observations.csv", output, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--check", action="store_true")
    attach(**vars(cli.parse_args()))
