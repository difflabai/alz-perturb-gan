"""Cluster solvent comparisons by drug family and by connected sets of plates."""

import argparse
import itertools

import numpy as np
import pandas as pd

from matched_wells import BASIC, LINES
from sources import STUDY, UNIT, dump, read, verify_source

METRICS = [k + s for k in BASIC for s in ["", "_control", "_diff"]] + ["independent"]
PANELS = ["Within blood estimate", "10 µM", "Below 10 µM", "All levels"]
N = 5000
SEED = 17122026


def panels(g):
    return [
        (PANELS[0], g[g.within]),
        (PANELS[1], g[g.pert_dose == 10]),
        (PANELS[2], g[g.pert_dose < 10]),
        (PANELS[3], g),
    ]


def components(rows):
    # Each connected set includes plates shared transitively across any drugs.
    parent = {}

    def root(p):
        while p != parent[p]:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    for plates in sorted(set(rows)):
        w = plates.split("|")
        for p in w:
            parent.setdefault(p, p)
        for p in w[1:]:
            a, b = root(w[0]), root(p)
            parent[max(a, b)] = min(a, b)
    return {q: root(q) for q in parent}


def balance(df):
    s = df.copy()
    s["mass"] = 1 / (
        s.groupby("key").pert_dose.transform("nunique")
        * s.groupby(UNIT).group.transform("nunique")
        * s.groupby("group").key.transform("size")
    )
    np.testing.assert_allclose(s.groupby("key").mass.sum(), 1)
    block = components(df.plates)
    s["block"] = s.plates.str.split("|", regex=False).str[0].map(block)
    assert not s.block.isna().any()
    return s


def interval(d):
    # Resample the entire contribution per cluster, retaining weights then normalizing.
    n = len(d)
    if n == 1:
        return np.full((2, len(METRICS)), np.nan)
    count = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=N)
    x = count @ d.to_numpy()
    return np.quantile(x[:, :-1] / x[:, -1, None], [0.025, 0.975], axis=0)


def delete(d):
    a = d.to_numpy()
    if len(a) < 2:
        return np.full((len(a), len(METRICS)), np.nan)
    y = a.sum(axis=0) - a
    return y[:, :-1] / y[:, -1, None]


def tally(g):
    places = set()
    allpairs = set()
    allctrl = set()
    triples = set()
    wells = set()
    for p, x in (
        g[["plates", "locations"]].drop_duplicates().itertuples(index=False, name=None)
    ):
        a, b = p.split("|"), x.split("|")
        places.update(a)
        allpairs.update(itertools.combinations(a, 2))
        allctrl.update(itertools.product(a, b))
        triples.update((q, r, h) for q, r in itertools.combinations(a, 2) for h in b)
        wells.update((p, k) for k in b)
    positives = g.hits.ge(2)
    return {
        "drugs": g.key.nunique(),
        "levels": g.groupby(UNIT).ngroups,
        "groups": g.group.nunique(),
        "records": len(g),
        "plates": len(places),
        "plate_sets": g.plates.nunique(),
        "plate_pairs": len(allpairs),
        "solvent_wells": len(allctrl),
        "solvent_sets": len(wells),
        "solvent_pairs": len(triples),
        "families": g.family.nunique(),
        "blocks": g.block.nunique(),
        "drugs_with_two": g[positives].key.nunique(),
        "drug_groups_with_two": g[positives].group.nunique(),
        "levels_with_two": g[positives].groupby(UNIT).ngroups,
        "drug_groups_agree": g[g.agree.ge(2)].group.nunique(),
        "solvent_signal_sets": int(
            g.controls_with_two.gt(0).groupby(g.plates).any().sum()
        ),
        "rows_with_two": int(positives.sum()),
        "background_rows": (g.controls_with_two / g.shared).sum(),
        "min_shared": g.shared.min(),
        "median_shared": g.shared.median(),
        "max_shared": g.shared.max(),
    }


def summarize(y, tag):
    g = balance(y)
    facts = tally(g)
    x = g[METRICS].mul(g.mass, axis=0)
    x["mass"] = g.mass
    total = x.sum().to_numpy()
    avg = total[:-1] / total[-1]
    z = pd.DataFrame({"metric": METRICS, "value": avg})
    misses = []
    for f in ["family", "block", "key"]:
        batches = x.groupby(g[f]).sum()
        if f != "key":
            z[f + "_low"], z[f + "_high"] = interval(batches)
        if f != "family":
            delta = delete(batches)
            if len(batches) > 1:
                z[f + "_min"], z[f + "_max"] = (
                    np.min(delta, axis=0),
                    np.max(delta, axis=0),
                )
            else:
                z[f + "_min"], z[f + "_max"] = np.nan, np.nan
            if tag["mode"] == "Main":
                a = pd.DataFrame(delta, columns=METRICS)
                a["omit"] = batches.index
                a["type"] = f
                a["weight"] = batches.mass.to_numpy()
                misses.append(a.assign(**tag))
    z["broad"] = z[["family_low", "block_low", "block_min", "key_min"]].gt(0).all(
        axis=1
    ) & z.metric.isin([m + "_diff" for m in BASIC])
    return z.assign(**facts, **tag), misses, g.assign(**tag)


def picks(main):
    original = read("../repeat_pattern/choices.csv")
    models = read("../repeat_pattern/models.csv")
    first = original[(original.budget == "ten") & (original.panel == "10 µM")]
    assert len(first) == len(models) and first.n.eq(10).all()
    sets = {q.method: q.keys.split("|") for q in first.itertuples()}
    baseline = set(sets["First"])
    values = main.groupby("key").repeat_diff.mean().to_dict()
    known = set(values)
    summary = []
    details = []

    def score(ids):
        return sum(values[x] for x in sorted(ids) if x in values)

    for name, keys in sets.items():
        z = set(keys)
        assert len(keys) == len(z) == 10
        for j, k in enumerate(keys):
            details.append(
                {
                    "method": name,
                    "rank": j + 1,
                    "key": k,
                    "shared": k in baseline,
                    "matched": k in known,
                    "difference": values.get(k),
                }
            )
        plus = z - baseline
        minus = baseline - z
        missing = len((plus | minus) - known)
        gap = (score(plus) - score(minus)) / 10
        both = len((z | baseline) - known) == 0
        summary.append(
            {
                "method": name,
                "matched": len(z & known),
                "common": len(z & baseline),
                "earlier": name.startswith("Earlier "),
                "average": score(z) / 10 if z <= known else None,
                "complete": both,
                "gap": gap if both else None,
                "disagreements": len(plus | minus),
                "missing_unique": missing,
                "lower": gap - missing / 10,
                "upper": gap + missing / 10,
            }
        )
    return pd.DataFrame(summary), pd.DataFrame(details)


def lookup(g):
    sel = read("selected.csv").set_index("key")
    ans = []
    for k, x in g[g.within].groupby("key"):
        q = k in sel.index

        def word(col, k=k, q=q):
            return (
                ("Yes" if sel.loc[k, col] else "No")
                if q and sel.loc[k, "matched"]
                else "Unknown"
            )

        pos = x[x.hits.ge(2)]
        ans.append(
            {
                "Medicine": x["name"].iloc[0],
                "ChEMBL": k,
                "Levels checked": x.pert_dose.nunique(),
                "Positive twice at any level": "Yes" if len(pos) else "No",
                "Levels positive twice in micromolar": " | ".join(
                    str(f) for f in sorted(pos.pert_dose.unique())
                ),
                "Same cell group positive twice at both selected levels": word(
                    "repeated"
                ),
                "Also passed nearby growth check": word("growth_clear"),
                "Drug-free positions positive twice across plate sets": int(
                    x.drop_duplicates("plates").controls_with_two.sum()
                ),
            }
        )
    return pd.DataFrame(ans).sort_values(
        ["Positive twice at any level", "Medicine"], ascending=[False, True]
    )


def run(check):
    verify_source()
    rows = read("groups.csv.gz")
    summary = []
    leave = []
    meds = []
    totals = []
    blocks = []
    for panel, y in panels(rows):
        for mode in LINES:
            mask = y["mode"].eq(mode)
            tag = {"panel": panel, "mode": mode}
            if not mask.any():
                totals.append(dict(**tag, drugs=0))
                continue
            z, missed, g = summarize(y[mask], tag)
            summary.append(z)
            leave.extend(missed)
            tagbase = dict(**tag, **tally(g))
            diff = z.set_index("metric").loc["repeat_diff"]
            totals.append(
                dict(
                    **tagbase, **z.set_index("metric").value.to_dict(), broad=diff.broad
                )
            )
            if mode == "Main":
                if panel == PANELS[0]:
                    dump("lookup.csv", lookup(g), check)
                key = g.groupby("key")
                w = g[METRICS].mul(g.mass, axis=0).groupby(g.key).sum()
                w = w.join(
                    key.agg(
                        name=("name", "first"),
                        family=("family", "first"),
                        blocks=("block", "nunique"),
                        levels=("pert_dose", "nunique"),
                        groups=("group", "size"),
                        hits=("hits", "sum"),
                        max_count=("hits", "max"),
                        positive_groups=("hits", lambda s: int(s.ge(2).sum())),
                    )
                )
                meds.append(w.reset_index().assign(panel=panel))
                blocks.extend(
                    {"panel": panel, "block": j, "plate": i}
                    for i, j in sorted(components(g.plates).items())
                )
    stats = pd.DataFrame(totals)
    results = pd.concat(meds, ignore_index=True)
    lists, detail = picks(results[results.panel.eq("10 µM")])
    for name, table in [
        ("coverage.csv", stats),
        ("medicines.csv", results),
        ("blocks.csv", pd.DataFrame(blocks)),
        ("intervals.csv", pd.concat(summary, ignore_index=True)),
        ("omissions.csv.gz", pd.concat(leave, ignore_index=True)),
        ("rankings.csv", lists),
        ("choices.csv", detail),
    ]:
        dump(name, table, check)
    print(
        STUDY,
        stats[stats["mode"].eq("Main")][
            ["panel", "drugs", "repeat", "repeat_control", "broad"]
        ].to_string(index=False),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
