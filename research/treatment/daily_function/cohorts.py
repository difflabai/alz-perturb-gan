"""Construct Round 1 medication groups without using later endpoints."""

from __future__ import annotations

import pandas as pd

from files import GROUPS, KEY, PAIRS, SET, STUDY, args, inputs, save, verify


def safe(number):
    return str(int(number)) if number >= 10 else "<10"


def ability(v, task, r):
    screened = v["WLKLIM" + str(r)]
    result = v[task + str(r)]
    return result.where(screened.eq(1) & result.between(1, 5)).mask(screened.eq(2), 1)


def eligible(v, study=STUDY):
    if study == "osteo":
        return v.fracture.eq(0)
    if study == "copd":
        return (v.EMPHDXY1.eq(1) | v.CHBRON1.eq(1)) & ability(v, "STPDIF", 1).eq(1)
    return v.COGLIM1.eq(2)


def rosters(v, rx, groups=GROUPS):
    first = rx[rx.PURCHRD.eq(1)].copy().reset_index(drop=True)
    first["known_year"] = first.RXBEGYRX.where(first.RXBEGYRX.between(1900, 2023))
    first["linked"] = first.PCIMPFLG.eq(1).astype(int)
    # Multum uses hyphens within a single combination product name.
    # A single generic must match literally to be usable.
    components = first.drug.str.split(r"\s*(?:-|;|/| and )\s*", regex=True).explode()
    counts = first.groupby(KEY).drug.nunique().rename("med_count").reset_index()
    people = v.merge(counts, on=KEY, validate="1:1")
    memberships = {}
    for r in groups.itertuples():
        names = {
            x.replace("_", " ")
            for x in (r.reference + " " + r.others + " " + r.extra_exclusions).split()
        }
        active = first[first.index.isin(components[components.isin(names)].index)]
        memberships[r.group] = active
        people = people.merge(
            active[KEY].drop_duplicates().assign(**{"uses_" + r.group: 1.0}),
            how="left",
            on=KEY,
            validate="1:1",
        )
        people["uses_" + r.group] = people["uses_" + r.group].fillna(0.0)
    for r in groups.itertuples():
        if r.restriction == "women_bone" and STUDY != "osteo":
            continue
        first_group = memberships[r.group]
        # A second drug, a combination or a different preparation within class
        # removes the person. Multiple purchases of one medicine count once.
        grp = first_group.groupby(KEY, as_index=False).agg(
            drug=("drug", "first"),
            products=("drug", "nunique"),
            orders=("drug", "size"),
            start=("known_year", "min"),
            matched=("linked", "max"),
        )
        grp = grp[(grp.products == 1) & grp.drug.isin([r.reference, *r.others.split()])]
        v = people.merge(grp, on=KEY, validate="1:1")
        v["start"] = v.start.where(v.start <= v.year)
        v["prior"] = v.start.lt(v.year)
        v["sustained"] = v.prior | v.orders.ge(2)
        if r.restriction == "women_bone":
            v = v[v.SEX.eq(2) & v.bone.eq(1)]
        elif r.restriction != "all":
            f = {
                "diabetes": "diabetes",
                "arthritis": "ARTHDXY1",
                "pressure": "HIBPDXY1",
                "cholesterol": "CHOLDXY1",
            }[r.restriction]
            v = v[v[f].eq(1)]
        yield r, v


def contrasts(people, rx):
    groups = {r.group: v for r, v in rosters(people, rx)}
    users = {}
    rows = []
    for p in PAIRS.itertuples():
        v = groups[p.group]
        pair = v.loc[v.drug.isin([p.first, p.second])].copy()
        pair["first"] = pair.drug.eq(p.first).astype(int)
        main = pair.loc[eligible(pair)]
        n = [main["first"].eq(k).sum() for k in [1, 0]]
        rows.append(
            {
                "group": p.group,
                "first": p.first,
                "second": p.second,
                "primary": int(p.first == SET["primary"]),
                "first_users": safe(n[0]),
                "second_users": safe(n[1]),
                "selected": int(min(n) >= 100),
            }
        )
        if min(n) >= 100:
            if main.duplicated(KEY).any():
                raise ValueError("Multiple participants in one contrast")
            users[p.first] = pair
    table = pd.DataFrame(rows)
    assert table.primary.sum() == 1
    return table, users


if __name__ == "__main__":
    a = args()
    verify(a.cache, a.download)
    people, rx, _ = inputs(a.cache)
    selected, _ = contrasts(people, rx)
    save(selected, "pairs", a.write)
    print(
        STUDY,
        "pairs with 100 users on both sides",
        selected.selected.sum(),
        "of",
        len(selected),
    )
