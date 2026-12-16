"""How much can we tell from the selected trials? No imputation of missing outcomes."""

import argparse
import math

from scipy.stats import t

from screen import emit, load


def arms(data, trial, a, b):
    items = {x["group"]: x for x in data if x["trial"] == trial}
    if len(items) != 2 and trial != "NCT04233112":
        raise ValueError("multiple classes or groups")
    x, y = (items[f"OG{i:03d}"] for i in (a, b))
    if any(
        q["estimate"] != "MEAN" or q["dispersion"] != "Standard Deviation"
        for q in (x, y)
    ):
        raise ValueError("need means and SD")
    return (
        float(x["value"]) - float(y["value"]),
        float(x["spread"]),
        float(y["spread"]),
        int(x["participants"]),
        int(y["participants"]),
    )


def welch(vx, vy, n, m):
    vx = vx**2 / n
    vy = vy**2 / m
    df = (vx + vy) ** 2 / (vx**2 / (n - 1) + vy**2 / (m - 1))
    return float(t.ppf(0.975, df) * math.sqrt(vx + vy))


def margin(s, u, n, m, rho):
    if n != m or not (-1 <= rho <= 1):
        raise ValueError("not a complete crossover")
    return float(
        t.ppf(0.975, n - 1)
        * math.sqrt(max(0, (s - u) ** 2 + 2 * s * u * (1 - rho)) / n)
    )


def entry(n, drug, measure, method, delta, half):
    return {
        "trial": n,
        "name": drug,
        "measure": measure,
        "calculation": method,
        "difference": f"{delta:.4f}",
        "low": f"{delta - half:.4f}",
        "high": f"{delta + half:.4f}",
    }


def visits():
    # Koenig et al., Tables 2 and 3. Use two-sided p of the one-df treatment test.
    # F(1, df) is t(df)^2. Invert the rounded p rather than the rounded F.
    n = "NCT01965756"
    for label, b, df, p, f in [
        ("Word list learning", 0.3093, 15, 0.6625, 0.20),
        ("Word list recall", 0.2294, 14, 0.2995, 1.16),
        ("Everyday function (DSRS)", -0.3780, 16, 0.6153, 0.26),
        ("Trails B", -18.2646, 13, 0.0337, 5.64),
    ]:
        ratio = t.isf(p / 2, df)
        if abs(ratio**2 - f) > 0.01:
            raise ValueError("inconsistent published F")
        yield entry(
            n,
            "metformin",
            label,
            f"reconstructed from coefficient with p={p} df={df}",
            b,
            abs(b / ratio) * t.ppf(0.975, df),
        )


def intervals(rows, study):
    cases = {
        "copd": [
            ("NCT00958919", "naloxone", "Breathlessness intensity", 1, 0, 14),
            ("NCT01378520", "ketoconazole", "Unpleasantness", 0, 1, 20),
        ],
        "osteo": [],
        "alz": [("NCT03811847", "methylphenidate", "RBANS", 0, 1, 7)],
    }
    for n, drug, metric, a, b, size in cases[study]:
        delta, s, u, j, k = arms(rows, n, a, b)
        if j != size or k != size:
            raise ValueError("check completion")
        for rho in [-1, 0, 0.5, 0.9, 1]:
            yield entry(
                n,
                drug,
                metric,
                f"conditional paired t interval if r={rho}",
                delta,
                margin(s, u, j, k, rho),
            )
    if study == "osteo":
        n = "NCT04233112"
        for a, b, label in [(1, 0, "Mock loading"), (3, 2, "Active loading")]:
            delta, s, u, j, k = arms(rows, n, a, b)
            for step in (0, 0.05):
                yield entry(
                    n,
                    "melatonin",
                    f"Femoral neck T-score, {label}",
                    f"Welch t, add {step} to each posted SD",
                    delta,
                    welch(s + step, u + step, j, k),
                )
    if study == "alz":
        yield from visits()


def run(check):
    (study,) = {x["study"] for x in load("../active_parent/plans.csv")}
    data = load("values.csv.gz")
    emit("uncertainty.csv", list(intervals(data, study)), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
