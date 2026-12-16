"""Evaluate only frozen selections and audit their technical repeats."""

import hashlib
from collections import defaultdict
from math import isclose

from eligibility import (
    BLOOD,
    JOINT,
    MAIN,
    QUESTIONS,
    ROUND,
    SINGLE,
    STUDY,
    checkarg,
    flag,
    in_range,
    index,
    inventory,
    lock,
    number,
    rows,
    save,
)


def maybe(x):
    return number(x) if x != "" else None


def consistent(r):
    if STUDY == "alz":
        return None
    yes = (
        (int(r["positive"]) >= 5 and number(r["median"]) > 0.05)
        if STUDY == "copd"
        else number(r["external"]) > 0.05
    )
    if str(yes) != r["consistent"]:
        raise ValueError("contrast mismatch")
    return yes


def paired(direct, first, later, minimum, cutoff):
    return {
        "repeat": None if later is None else min(first, later) > cutoff,
        "strict": None if later is None else min(minimum, direct) > cutoff,
        "mean": direct > cutoff,
    }


def audit(plate, level, cuts, extra):
    p = sorted(plate, key=lambda x: (x["rank"], x["rna_plate"]))
    n = len(p)
    if n == 0 or n != int(level["plates"]) or n != len({r["rna_plate"] for r in p}):
        raise ValueError("plate count")
    for r in p:
        if (
            r["rank"]
            != hashlib.sha256(
                ("well-review-20261216|" + r["rna_plate"]).encode()
            ).hexdigest()
        ):
            raise ValueError("plate order")
    rec = {
        "plates": n,
        "first_plate": p[0]["rna_plate"],
        "other_plates": "|".join(x["rna_plate"] for x in p[1:]),
    }
    for view, prefix, fst in [("direct", "", "first"), ("separate", "pg_", "first_pg")]:
        cut = cuts[view]
        first = number(level[fst])
        later = maybe(level["later_" + view])
        values = [number(x[view]) for x in p]
        avg = number(level[view])
        least = min(values)
        if (
            first != values[0]
            or least != number(level[prefix + "lowest"])
            or (n == 1) != (later is None)
        ):
            raise ValueError("plate component")
        if n <= 2 and not isclose(
            avg if n == 1 else later, values[-1], rel_tol=1e-10, abs_tol=1e-12
        ):
            raise ValueError("separate plate")
        fields = {
            "first": first,
            "others": later,
            "all": avg,
            "lowest": least,
            "cut": cut,
            "first_over": first > cut,
            "others_over": later > cut if later is not None else None,
            **paired(avg, first, later, least, cut),
        }
        rec.update({prefix + k: v for k, v in fields.items()})
    control = all(int(r["controls"]) >= 4 for r in p)
    if control != (level["adjusted_direct"] != ""):
        raise ValueError("solvent coverage")
    rec["adjusted_strict"] = (
        min(
            [number(level["adjusted_direct"])]
            + [number(r["adjusted_direct"]) for r in p]
        )
        > cuts["direct"]
        if control and n >= 2
        else None
    )
    rec["growth"] = level["growth"]
    rec["growth_anchor"] = level["anchor"]
    rec["other_check"] = consistent(extra)
    return rec


def evidence(ranks, wider):
    _current, allplates, held, usable = inventory(ranks, wider)
    cuts = {
        r["view"]: number(r["cutoff"]) for r in rows("individual_wells/cutoffs.csv")
    }
    checks = index(rows("plasma_review/current.csv"))
    plates = defaultdict(list)
    for r in rows("individual_wells/plates.csv.gz"):
        if r["key"] in ranks:
            plates[r["key"], number(r["pert_dose"])].append(r)
    if allplates != {k: {r["rna_plate"] for r in group} for k, group in plates.items()}:
        raise ValueError("source plate mismatch")
    other = (
        {}
        if STUDY == "alz"
        else {
            (r["key"], number(r["pert_dose"])): r
            for r in rows("individual_wells/other_views.csv.gz")
        }
    )
    out = {}
    for r in rows("individual_wells/levels.csv.gz"):
        k = r["key"]
        if k not in ranks:
            continue
        d = number(r["pert_dose"])
        if d not in usable[k]:
            continue
        if (k, d) in out or (k, d) in held or wider[k]["family"] != r["family"]:
            raise ValueError("key " + k)
        info = audit(plates[k, d], r, cuts, other[k, d] if STUDY != "alz" else None)
        if info["plates"] != usable[k][d]:
            raise ValueError("coverage mismatch")
        out[k, d] = info
    if out.keys() != {(k, d) for k, v in usable.items() for d in v}:
        raise ValueError("missing reading")
    return checks, usable, out


def both(records, field):
    vals = [r[field] for r in records]
    if any(a is None for a in vals):
        return None
    return all(vals)


def growth(t):
    if "warning" in t:
        return "warning"
    if "unknown" in t:
        return "unknown"
    if set(t) != {"clear"}:
        raise ValueError(t)
    return "clear"


def below(value, limit):
    return value <= number(limit) if limit else None


def clean(r):
    return {k: flag(v) if type(v) == bool or v is None else v for k, v in r.items()}


def summary(q, k, ds, levels, cur, wider, ranks, usable):
    pts = [levels[k, d] for d in ds]
    a = cur[k]["free_peak_min_uM"]
    b = cur[k]["free_peak_max_uM"]
    upper = in_range(usable[k], b)
    field = "mean" if q == SINGLE else "repeat"
    gene = both(pts, field)
    if gene is None:
        raise ValueError("unobserved endpoint")
    return clean(
        {
            "scope": q,
            "key": k,
            "name": ranks[k]["name"],
            "family": wider[k]["family"],
            "higher_uM": ds[0],
            "lower_uM": ds[1] if len(ds) == 2 else "",
            "plates_high": pts[0]["plates"],
            "plates_low": pts[1]["plates"] if len(ds) == 2 else "",
            "first": both(pts, "first_over"),
            "other": both(pts, "others_over"),
            "pass": gene,
            "pg_pass": both(pts, "pg_" + field),
            "strict": both(pts, "strict"),
            "pg_strict": both(pts, "pg_strict"),
            "adjusted_strict": both(pts, "adjusted_strict"),
            "mean": both(pts, "mean"),
            "second_contrast": both(pts, "other_check"),
            "growth": growth([r["growth"] for r in pts]),
            "growth_high": pts[0]["growth"],
            "growth_low": pts[1]["growth"] if len(ds) == 2 else "",
            "free_min_uM": a,
            "free_max_uM": b,
            "fits_min": below(ds[0], a),
            "fits_max": below(ds[0], b),
            "same_pair_at_max": ds == upper if b and q in {BLOOD, SINGLE} else None,
            "prior_decision": cur[k]["result"],
            "source": cur[k]["reference"],
        }
    )


def counts(q, obs, lists):
    passers = [r for r in obs.values() if r["pass"]]
    return {
        "scope": q,
        "drugs": len(obs),
        "families": len({r["family"] for r in obs.values()}),
        "methods": len(lists),
        "first_over": sum(r["first"] == 1 for r in obs.values()),
        "other_over": sum(r["other"] == 1 for r in obs.values()),
        "pass": len(passers),
        "pg_pass": sum(r["pg_pass"] for r in obs.values()),
        "both_views": sum(r["pg_pass"] for r in passers),
        "strict": sum(r["strict"] == 1 for r in obs.values()),
        "adjusted_tested": sum(r["adjusted_strict"] != "" for r in obs.values()),
        "adjusted_strict": sum(r["adjusted_strict"] == 1 for r in obs.values()),
        "mean": sum(r["mean"] for r in obs.values()),
        "second_known": sum(r["second_contrast"] != "" for r in passers),
        "second_yes": sum(r["second_contrast"] == 1 for r in passers),
        "fits_min": sum(r["fits_min"] == 1 for r in passers),
        "fits_max": sum(r["fits_max"] == 1 for r in passers),
        "free_unknown": sum(r["fits_max"] == "" for r in passers),
        **{
            "growth_" + v: sum(r["growth"] == v for r in passers)
            for v in ("clear", "warning", "unknown")
        },
        "growth_and_range": sum(
            r["growth"] == "clear" and r["fits_min"] == 1 for r in passers
        ),
        "in_any_list": sum(
            k in set().union(*map(set, lists.values()))
            for k, r in obs.items()
            if r["pass"]
        )
        if lists
        else "",
    }


def evaluate(check):
    ranks, wider, _original, pools, lists = lock(True)
    current, usable, levels = evidence(ranks, wider)
    poolrows = {}
    detail = []
    available = set()
    overview = []
    for q in QUESTIONS:
        records = {
            k: summary(q, k, ds, levels, current, wider, ranks, usable)
            for k, ds in pools[q].items()
        }
        poolrows[q] = records
        detail.extend(records.values())
        available.update((k, d) for k, ds in pools[q].items() for d in ds)
        overview.append(counts(q, records, lists[q]))
        print(q, len(records), overview[-1]["pass"], "strict", overview[-1]["strict"])
    save(
        "measurements.csv",
        [
            clean({"key": k, "name": ranks[k]["name"], "level_uM": d, **levels[k, d]})
            for k, d in sorted(available)
        ],
        check,
    )
    save("tests.csv", detail, check)
    save("summary.csv", overview, check)
    known = poolrows[MAIN]
    outcomes = [
        {"id": k, "outcome": "pass" if r["pass"] else "fail"} for k, r in known.items()
    ]
    save(ROUND / "outcomes.csv", outcomes, check)
    sensitive = []
    for k, r in known.items():
        if not r["pass"]:
            continue
        support = poolrows[JOINT].get(k)
        low = poolrows[BLOOD].get(k)
        sensitive.append(
            {
                **r,
                "lower_with_repeats": support["lower_uM"] if support else "",
                "at_both": support["pass"] if support else "",
                "pair_in_range": low["pass"] if low else "",
                "picked_by": "|".join(m for m, ids in lists[MAIN].items() if k in ids),
            }
        )
    save(
        "signals.csv",
        sensitive,
        check,
        list(next(iter(known.values())))
        + ["lower_with_repeats", "at_both", "pair_in_range", "picked_by"],
    )
    return poolrows


if __name__ == "__main__":
    evaluate(checkarg())
