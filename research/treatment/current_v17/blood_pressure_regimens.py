"""Build a pair-specific roster with identical companion ingredients on each side."""

import re
from functools import lru_cache

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import blood_pressure_nhanes as n
require_local(n, n.h)
h = n.h
SPLIT = r"\s*(?:-|;|/| and )\s*"
EXTRA = {
    "arb": "candesartan_cilexetil olmesartan_medoxomil azilsartan_medoxomil",
    "calcium": "diltiazem verapamil bepridil clevidipine azelnidipine lercanidipine lacidipine manidipine",
    "thiazide": "hydrochlorothiazide chlorthalidone chlorothiazide indapamide metolazone bendroflumethiazide polythiazide methyclothiazide trichlormethiazide quinethazone hydroflumethiazide benzthiazide cyclothiazide",
}
INCLUDE = ("arb", "ace", "calcium", "beta", "thiazide")


def classes():
    base = h.base.GROUPS
    result = {}
    for cat in INCLUDE:
        rows = base[base.group == cat]
        if len(rows) != int(cat != "thiazide"):
            raise ValueError("Check class list")
        group = [EXTRA.get(cat, "")]
        for row in rows.itertuples():
            group.extend([row.reference, row.others, row.extra_exclusions])
        for k in " ".join(group).split():
            name = k.replace("_", " ")
            if name in result:
                raise ValueError("Duplicate medication")
            result[name] = cat
    b = h.groups().query("group=='bp'").iloc[0]
    prev = {
        s.replace("_", " ")
        for s in (b.reference + " " + b.others + " " + b.extra_exclusions).split()
    }
    if prev != {k for k, v in result.items() if v != "beta"}:
        raise ValueError("Unmatched prior roster")
    return result


CLASS = classes()


@lru_cache(None)
def unpack(drug):
    return tuple(re.split(SPLIT, drug))


def assign(products, target):
    components = set()
    sources = []
    for q in products:
        parts = unpack(q)
        if not set(parts) & CLASS.keys():
            continue
        if (
            not set(parts) <= CLASS.keys()
            or len(set(parts)) != len(parts)
            or components.intersection(parts)
        ):
            return None
        components.update(parts)
        if target in parts:
            sources.append(q)
    if len(sources) != 1:
        return None
    other = components - {target}
    if any(CLASS[c] == CLASS[target] for c in other):
        return None
    return (
        sources[0],
        tuple(sorted(other)),
        any(len(unpack(q)) > 1 for q in products if set(unpack(q)) & CLASS.keys()),
    )


def targets(rx, keys, exam):
    # Only group first-window products with a recognized pressure ingredient.
    products = rx["drug"].fillna("")
    if not products.index.is_unique:
        raise ValueError("Duplicate source row index")
    relevant = {q for q in products.unique() if set(unpack(q)) & CLASS.keys()}
    first = rx.loc[products.isin(relevant)].copy()
    records = []
    for person, g in first.groupby(keys, sort=False):
        if len(keys) == 1 and not isinstance(person, tuple):
            person = (person,)
        names = sorted(set(g.drug))
        for target in sorted(set().union(*(unpack(q) for q in names)) & set(h.SURVEY)):
            result = assign(names, target)
            if result is None:
                continue
            product, regimen, mixed = result
            rows = g[g.drug == product]
            data = {
                **dict(zip(keys, person, strict=True)),
                "drug": target,
                "companions": regimen,
                "combo": mixed,
            }
            if exam:
                if len(rows) != 1 or not 180 <= rows.RXDDAYS.iloc[0] <= 36500:
                    continue
                data.update(rows[["RXDDAYS", "RXDCOUNT", "RXQSEEN"]].iloc[0].to_dict())
            else:
                active = rows.RXBEGYRX.where(rows.RXBEGYRX.between(1900, 2023))
                data.update(
                    start=active.min(),
                    matched=int(rows.PCIMPFLG.eq(1).any()),
                    orders=len(rows),
                )
            records.append(data)
    result = pd.DataFrame(records)
    if result.duplicated([*keys, "drug"]).any():
        raise ValueError("Repeated candidate")
    return result


def roster(people, rx, exam):
    keys = n.select.KEYS if exam else h.base.KEY
    if exam:
        old = n.roster(people, rx)
        first = rx.copy()
        population = people.loc[people.BPQ020.eq(1)].copy()
    else:
        old = h.roster(people, rx)
        first = rx[rx.PURCHRD.eq(1)].copy().reset_index(drop=True)
        population = people.loc[people.HIBPDXY1.eq(1)].copy()
        population = population.merge(
            first.groupby(keys, as_index=False)
            .drug.nunique()
            .rename(columns={"drug": "med_count"}),
            on=keys,
            validate="1:1",
        )
    candidates = targets(first, keys, exam)
    v = population.merge(candidates, on=keys, validate="1:m")
    if not exam:
        v["start"] = v.start.where(v.start <= v.year)
        v["prior"] = v.start.lt(v.year)
        v["sustained"] = v.prior | v.orders.ge(2)
    # Reapply flags only for classes outside those forced identical or excluded.
    products = first.drug.fillna("")
    for item in h.base.GROUPS.itertuples():
        if item.group in INCLUDE:
            continue
        named = {
            q.replace("_", " ")
            for q in (
                item.reference + " " + item.others + " " + item.extra_exclusions
            ).split()
        }
        if named & CLASS.keys():
            raise ValueError("Companion list overlaps another adjustment group")
        users = [p for p in products.unique() if set(unpack(p)) & named]
        flag = "uses_" + item.group
        positive = first.loc[products.isin(users), keys].drop_duplicates()
        positive[flag] = 1.0
        v = v.merge(positive, how="left", on=keys, validate="m:1")
        v[flag] = v[flag].fillna(0.0)
    check = v.loc[
        ~v.combo & v.companions.map(lambda c: all(CLASS[k] == "beta" for k in c))
    ]
    # Use the unmodified published reader as the reference. A mixed or duplicate
    # beta blocker can legitimately be dropped under the stricter product rule.
    ids = keys + ["drug"]
    if not len(check) or check.duplicated(ids).any():
        raise ValueError("Missing control")
    a = check.set_index(ids).sort_index()
    b = old.set_index(ids, verify_integrity=True).sort_index()
    if not a.index.isin(b.index).all():
        raise ValueError("Unexpected candidate among controls")
    removed = b.loc[~b.index.isin(a.index)]
    if not removed.uses_beta.eq(1).all():
        raise ValueError("Baseline control lost")
    variables = [k for k in a if k.startswith("uses_")] + (
        ["RXDDAYS", "RXDCOUNT", "RXQSEEN"]
        if exam
        else ["start", "prior", "sustained", "matched", "orders", "med_count"]
    )
    pd.testing.assert_frame_equal(
        a[variables], b.loc[a.index, variables], check_dtype=False, check_exact=True
    )
    if set(v.drug) != set(h.SURVEY) & set(v.drug):
        raise ValueError("Not a target")
    return v, old


def contrast(v, first, second, keys, separate=False):
    if (first, second) not in h.PAIRS:
        raise ValueError("Unregistered pair")
    block = {CLASS[first], CLASS[second]}
    selected = v.loc[v.drug.isin([first, second])].copy()
    selected = selected.loc[
        selected.companions.map(
            lambda c: not block.intersection(CLASS[k] for k in c)
        ).astype(bool)
    ]
    if separate:
        selected = selected.loc[~selected.combo]
    if selected.duplicated(keys).any():
        raise ValueError("Participant on both drugs")
    return selected.assign(first=selected.drug.eq(first).astype(int))


def shared(v, observed):
    if not observed.index.equals(v.index) or observed.isna().any():
        raise ValueError("Misaligned eligibility")
    c = v.loc[observed]
    counts = (
        c.groupby(["companions", "first"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=[0, 1], fill_value=0)
    )
    enough = counts.index[counts.min(axis=1) >= 5]
    result = v.loc[v.companions.isin(enough)].copy()
    result["uses_combo"] = result.combo.astype(float)
    # Include separate indicators without publishing the small stratum identities.
    for j, key in enumerate(sorted(enough)):
        result["uses_regimen_" + str(j)] = result.companions.map(
            lambda q, key=key: float(q == key)
        ).astype(float)
    return result
