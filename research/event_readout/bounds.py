"""Identify ranges of personal event prevention and harm from randomized arm risks."""

from scipy.stats import binomtest

from readout import ROOT, TIMING, rows, write


def limits(a, c):
    if not 0 <= a <= 1 or not 0 <= c <= 1:
        raise ValueError("Expected probabilities")
    return dict(
        prevented_min=max(0.0, c - a),
        prevented_max=min(c, 1 - a),
        caused_min=max(0.0, a - c),
        caused_max=min(a, 1 - c),
    )


def from_counts(name, a, c, *, comparisons=2):
    active, control = [k / n for k, n in (a, c)]
    (al, ah), (cl, ch) = [
        binomtest(k, n).proportion_ci(1 - 0.05 / comparisons, method="exact")
        for k, n in (a, c)
    ]
    return dict(
        outcome=name,
        active=active,
        control=control,
        **limits(active, control),
        outer_prevented_min=max(0, cl - ah),
        outer_prevented_max=min(ch, 1 - al),
        outer_caused_min=max(0, al - ch),
        outer_caused_max=min(ah, 1 - cl),
    )


def endpoint_counts():
    return {
        r["setting"]: [
            (int(r[a + "_events"]), int(r[a + "_n"])) for a in ("active", "control")
        ]
        for r in rows(TIMING / "effects.csv")
    }


def reported():
    data = []
    for row in rows(ROOT / "reported_risks.csv"):
        a, c = (float(row[k]) for k in ("active", "control"))
        data.append(dict(outcome=row["outcome"], active=a, control=c, **limits(a, c)))
    write("reported_bounds.csv", data)


def main():
    arms = ["modified", "standard"]
    margin = endpoint_counts()["week76"]
    groups = {}
    for row in rows(TIMING / "clinical_counts.csv"):
        groups.setdefault(row["outcome"], {})[row["arm"]] = (
            int(row["events"]),
            int(row["total"]),
        )
    genotype = {
        name: [pair[a] for a in arms]
        for name, pair in groups.items()
        if name.startswith("ARIA-E, APOE")
    }
    genotype["ARIA-E, unclassified genotype"] = [
        tuple(
            margin[i][j] - sum(pair[i][j] for pair in genotype.values())
            for j in range(2)
        )
        for i in range(2)
    ]
    table = [
        from_counts("Any ARIA-E, week 76", *margin),
        from_counts(
            "Symptomatic ARIA-E, week 76",
            *(groups["Symptomatic ARIA-E"][a] for a in arms),
        ),
    ]
    stratum = [
        from_counts(name, *pair, comparisons=2 * len(genotype))
        for name, pair in genotype.items()
    ]
    overall = sum(n for k, n in margin)
    weights = [sum(n for k, n in pair) / overall for pair in genotype.values()]
    table += stratum
    table.append(
        dict(
            outcome="Any ARIA-E, standardized to pooled genotype mix",
            **{
                key: sum(w * r[key] for w, r in zip(weights, stratum, strict=True))
                for key in stratum[0]
                if key != "outcome"
            },
        )
    )
    write("event_bounds.csv", table)
    reported()


if __name__ == "__main__":
    main()
