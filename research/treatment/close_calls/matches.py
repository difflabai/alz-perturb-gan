"""Set up first and second readings without viewing the evaluation scores."""

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

from selective import KEYS, STUDY, base, io, read, save

# isort: split
from catalog import UNIT, inventory, panel
from layout import build


def historic():
    h = base(True).merge(
        read("borrow_cells/history_drugs.csv", ["key", "name", "family", "inchikey"]),
        on=["key", "family"],
        validate="1:1",
    )
    b = panel()
    if (
        len(h) != len(base(True))
        or set(h.family) & set(b.family)
        or set(h.inchikey) & set(b.inchikey)
    ):
        raise ValueError("History group overlaps")
    # History wells are in the wider archive. Reuse its identity checks.
    m = inventory(h.assign(fold=0), True).assign(fold=-1)
    p = read("wider_plates/drugs.csv.gz", ["key", "main_peak"]).set_index("key")
    m["fit"] = m.pert_dose.le(pd.to_numeric(m.key.map(p.main_peak).replace("", np.nan)))
    m = m.merge(
        read("wider_plates/levels.csv.gz", [*UNIT[:2], "growth"]),
        on=UNIT[:2],
        validate="m:1",
    )
    m["clear"] = m.growth.eq("clear")
    return m


def together(q):
    x = q[q.fold.eq(-1)].copy()
    x["t1"] = x["t2"] = x.held
    return x.drop(columns=["held", "exclusive"]).reset_index(drop=True)


def repeats(m):
    z = io("unpaired")
    wells = {}
    other = defaultdict(list)
    for r in m.itertuples():
        if r.controls >= 4:
            wells[r.key, r.pert_dose, r.rna_plate] = r
            other[r.key, r.pert_dose, r.cell].append(r.rna_plate)
    # Eligibility only. The Ginkgo score columns stay out of the source features.
    ex = read("borrow_cells/profiles.csv", ["key", "role", "used"])
    valid = set(ex[ex.role.eq("listed") & ex.used.gt(0)].key)
    rows = []
    for r in z.itertuples():
        left = other[r.left, r.dose, r.cell]
        right = other[r.right, r.dose, r.cell]
        if r.a not in left or r.b not in right or set(left) & set(right):
            raise ValueError("Nonexclusive source")
        p = next((u for u in left if u != r.a), "")
        q = next((u for u in right if u != r.b), "")
        can = bool(p and q)
        changed = moved = False
        if can:
            if len({r.a, r.b, p, q}) != 4:
                raise ValueError("Overlap")
            pairs = [
                (wells[k, r.dose, a], wells[k, r.dose, b])
                for k, a, b in ((r.left, r.a, p), (r.right, r.b, q))
            ]
            changed = all(x.project != y.project for x, y in pairs)
            moved = all(
                set(x.positions.split("|")).isdisjoint(y.positions.split("|"))
                for x, y in pairs
            )
        external = r.dose == 10 and r.left in valid and r.right in valid
        rows.append(
            {
                "t1": p,
                "t2": q,
                "repeat": can,
                "different": changed,
                "moved": moved,
                "external": external,
                "missing_sources": int(not p) + int(not q),
            }
        )
    z = pd.concat([z, pd.DataFrame(rows)], axis=1)
    return z


def sizes(t):
    return {
        "readings": len(t),
        "pairs": len(t.drop_duplicates(KEYS[:2])),
        "drugs": len(set(t.left) | set(t.right)),
        "families": len(set(t.left_family) | set(t.right_family)),
    }


def scopes(t):
    x = t.dose.eq(10)
    return {
        "High": x,
        "Lower": ~x,
        "Blood": t.fit,
        "Blood and growth": t.fit & t.clear,
        "Growth at high": x & t.clear,
        "High moved": x & t.moved,
        "High other project": x & t.different,
        "Lower moved": ~x & t.moved,
        "Lower other project": ~x & t.different,
        "Blood moved": t.fit & t.moved,
    }


def prepare(check=False):
    b = panel()
    m = inventory(b, False)
    dev = inventory(b, True)
    h = historic()
    hist, _, coverage = build(b, dev, h)
    f = together(hist)
    q = together(io("pairs"))
    z = repeats(m)
    summary = []
    for group, src in (("Listed", q), ("History", f), ("Separate", z)):
        for scope, flag in scopes(src).items():
            t = src[flag]
            summary.append(
                dict(group=group, scope=scope, condition="original", **sizes(t))
            )
            if group == "Separate":
                for label, sel in [
                    ("no second plates", t.missing_sources.eq(2)),
                    ("only one second plate", t.missing_sources.eq(1)),
                    ("both second plates", t.repeat),
                    ("external", t.external),
                ]:
                    summary.append(
                        dict(group=group, scope=scope, condition=label, **sizes(t[sel]))
                    )
    z = z[z.repeat | z.external].copy()
    cols = [
        "fold",
        "dose",
        "cell",
        "left",
        "right",
        "left_family",
        "right_family",
        "a",
        "b",
        "t1",
        "t2",
        "moved",
        "different",
        "fit",
        "clear",
        "direct",
        "plates",
        "repeat",
        "external",
    ]
    full = pd.concat(
        [
            q.assign(group="Listed", repeat=False, external=False),
            f.assign(group="History", repeat=False, external=False),
            z.assign(group="Separate"),
        ],
        ignore_index=True,
    )[["group", *cols]]
    if (
        full.duplicated(KEYS).any()
        or not full.fold.eq(-1).all()
        or not full.left_family.ne(full.right_family).all()
    ):
        raise ValueError("Comparison set changed")
    save("cases.csv.gz", full, check)
    save("history_counts.csv", coverage, check)
    save("eligibility.csv", pd.DataFrame(summary), check)
    print(
        STUDY,
        "rows",
        full.group.value_counts().to_dict(),
        "repeats",
        full.repeat.sum(),
        "external",
        full.external.sum(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    prepare(p.parse_args().check)
