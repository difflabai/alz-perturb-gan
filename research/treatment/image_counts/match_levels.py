"""Use image counts to check coverage at measured levels. No interpolated response."""

import argparse
import itertools

import numpy as np
import pandas as pd

from image_common import HERE, ROOT, STUDY, read, save


def factor(a, b):
    return max(a / b, b / a)


def literal(a, b):
    # The paper uses 2 decimals. Include corresponding rounded labels and unrounded powers of three.
    return abs(a - b) <= 1e-12 or any(
        abs(a - round(b, k)) <= 1e-12 for k in range(2, 10)
    )


def allowed(r, level, tol):
    return literal(r, level) if tol == 1 else factor(r, level) <= tol


def link_levels(drugs, levels):
    p = read(ROOT / "growth_panels/prism.csv")
    r = read(ROOT / "individual_wells/levels.csv.gz")
    source = read(ROOT / "available_peaks/material.csv")
    bad = set(
        source.key[
            (~source.decision.isin(["consistent", "supported by earlier structure"]))
            & (source.passing_wells > 0)
        ]
    )
    z = levels.merge(
        drugs[["key", "name", "result", "gap", "free_peak_min_uM", "reference"]],
        on="key",
        validate="m:1",
    )
    if z.key.isin(bad).any():
        raise ValueError("Review held stock before matching RNA")
    z["in_range"] = z.level.le(z.free_peak_min_uM)
    z["prior_level"] = np.nan
    z["growth"] = "unknown"
    z["previous_panel"] = np.nan
    z["previous_lung"] = np.nan
    cutoff = (
        read(ROOT / "individual_wells/cutoffs.csv")
        .set_index("view")
        .at["direct", "cutoff"]
    )
    priors = {k: t for k, t in p.groupby("key")}
    genes = {k: t for k, t in r.groupby("key")}
    links = []
    for row in z.itertuples():
        if row.key in priors:
            choices = [
                (factor(i.anchor, row.level), i.anchor, i)
                for i in priors[row.key].itertuples()
                if factor(i.anchor, row.level) <= 2
            ]
            if choices:
                _, _, item = min(choices)
                if item.panel < 0.8 or (STUDY == "copd" and item.A549 < 0.8):
                    growth = "warning"
                elif pd.notna(item.panel) and (STUDY != "copd" or pd.notna(item.A549)):
                    growth = "clear"
                else:
                    growth = "unknown"
                z.loc[
                    row.Index,
                    ["prior_level", "growth", "previous_panel", "previous_lung"],
                ] = [item.anchor, growth, item.panel, item.A549]
        if not row.in_range:
            continue
        for other in genes[row.key].itertuples():
            if other.pert_dose > row.free_peak_min_uM or not allowed(
                other.pert_dose, row.level, 2
            ):
                continue
            repeat = (
                other.plates >= 2
                and other.first > cutoff
                and other.later_direct > cutoff
            )
            links.append(
                {
                    "key": row.key,
                    "name": row.name,
                    "step": row.step,
                    "image": row.level,
                    "rna": other.pert_dose,
                    "plates": other.plates,
                    "earlier_check": other.growth,
                    "ratio": row.ratio,
                    "warning": row.warning,
                    "strong": row.strong,
                    "first": other.first,
                    "rest": other.later_direct,
                    "cut": cutoff,
                    "repeat": int(repeat) if other.plates >= 2 else -1,
                    "nominal": literal(other.pert_dose, row.level),
                    "distance": factor(other.pert_dose, row.level),
                }
            )
    return z, pd.DataFrame(links)


def separate(a, b):
    return factor(a, b) >= 2 - 1e-10


def pairs(t):
    for x, y in itertools.combinations(t.itertuples(), 2):
        if (
            separate(x.image, y.image)
            and separate(x.rna, y.rna)
            and (x.rna - y.rna) * (x.image - y.image) > 0
        ):
            yield x, y


def align(links):
    recs = []
    for key, t in links.groupby("key"):
        rec = {"key": key}
        for label, test in [
            ("nominal", t.nominal),
            ("close", t.distance <= 1.25),
            ("wide", t.distance <= 2),
        ]:
            u = t[test]
            q = list(pairs(u))
            rec.update(
                {
                    label + "_single": int(not u.empty),
                    label + "_open_single": int(u.earlier_check.eq("unknown").any()),
                    label + "_pair": int(bool(q)),
                    label + "_missing": int(
                        any(
                            a.earlier_check == "unknown" or b.earlier_check == "unknown"
                            for a, b in q
                        )
                    ),
                    label + "_no_prior": int(
                        any(
                            a.earlier_check == b.earlier_check == "unknown"
                            for a, b in q
                        )
                    ),
                    label + "_repeated": int(
                        any(min(a.plates, b.plates) >= 2 for a, b in q)
                    ),
                    label + "_hits": int(any(a.repeat == b.repeat == 1 for a, b in q)),
                    label + "_clean": int(
                        any(
                            a.repeat == b.repeat == 1 and a.warning == b.warning == 0
                            for a, b in q
                        )
                    ),
                }
            )
        recs.append(rec)
    return pd.DataFrame(recs)


def plans(z):
    p = read(ROOT / "active_parent/plans.csv")
    p = p[p.kept].copy()
    rows = []
    for r in p.itertuples():
        a = z[z.key.eq(r.key) & z.level.le(r.min_free)]
        for tol in (1.25, 2.0):
            close = []
            options = []
            for t in a.itertuples():
                dist = min(factor(t.level, b) for b in (r.new_high, r.new_low))
                if dist <= tol:
                    close.append(t)
            for hi, lo in itertools.permutations(close, 2):
                if (
                    hi.level < 2 * lo.level
                    or max(factor(hi.level, r.new_high), factor(lo.level, r.new_low))
                    > tol
                ):
                    continue
                options.append(
                    (
                        max(factor(hi.level, r.new_high), factor(lo.level, r.new_low)),
                        hi.level,
                        lo.level,
                        hi,
                        lo,
                    )
                )
            out = {
                "key": r.key,
                "name": r.name,
                "tolerance": tol,
                "limit": r.min_free,
                "planned_high": r.new_high,
                "planned_low": r.new_low,
                "available": int(r.key in set(z.key)),
                "near": len(close),
                "warnings": sum(t.warning == 1 for t in close),
                "stronger": sum(t.strong == 1 for t in close),
                "pair": bool(options),
            }
            if options:
                _, _, _, hi, lo = min(options)
                out.update(
                    high=hi.level,
                    low=lo.level,
                    ratio_high=hi.ratio,
                    ratio_low=lo.ratio,
                    warn_high=hi.warning,
                    warn_low=lo.warning,
                    strong_high=hi.strong,
                    strong_low=lo.strong,
                )
            rows.append(out)
    return pd.DataFrame(rows)


def run(check):
    image = read(HERE / "all_drugs.csv")
    current = read(ROOT / "parent_levels/current.csv")
    levels = read(HERE / "all_levels.csv")
    ref = read(ROOT / "extended/enrolled.csv").set_index("key")
    images = read(HERE / "materials.csv").query("decision=='include'").set_index("key")
    subset = current[current.key.isin(image.key)]
    if not np.array_equal(
        subset.key.map(ref.inchikey), subset.key.map(images.inchikey)
    ):
        raise ValueError("Parent mismatch")
    cmp = current[
        ["key", "name", "result", "gap", "reference", "free_peak_min_uM"]
    ].merge(image.drop(columns="name"), on="key", validate="1:1")
    z, links = link_levels(cmp, levels)
    matched = align(links).set_index("key")
    records = []
    for key, t in z.groupby("key"):
        good = t[t.in_range]
        score = t[t.step.lt(2)]
        rows = {
            "key": key,
            "levels": len(good),
            "warn_levels": int(good.warning.eq(1).sum()),
            "strong_levels": int(good.strong.eq(1).sum()),
            "strong_inner_levels": int(good.strong_inner.eq(1).sum()),
            "prior_levels": int(good.growth.ne("unknown").sum()),
            "open_levels": int(good.growth.eq("unknown").sum()),
            "prior_within": int(
                (
                    good.growth.ne("unknown")
                    & good.prior_level.le(good.free_peak_min_uM)
                ).sum()
            ),
            "high_prior": score.iloc[0].growth,
            "next_prior": score.iloc[1].growth,
        }
        records.append(rows)
    table = cmp.merge(pd.DataFrame(records), on="key", validate="1:1").join(
        matched, on="key", validate="1:1"
    )
    for c in matched.columns:
        table[c] = table[c].fillna(0).astype(int)
    table["previous_signal"] = table.key.isin(
        read(ROOT / "specificity/matches.csv").key
    )
    table["two_in_range"] = table.levels.ge(2)
    table["missing_pair"] = table.two_in_range & table.prior_levels.lt(2)
    table["no_prior"] = table.two_in_range & table.prior_levels.eq(0)
    table["at_least_two"] = table.warn_levels.ge(2)
    table["two_stronger"] = table.strong_levels.ge(2)
    table["two_inner"] = table.strong_inner_levels.ge(2)
    table["incomplete"] = table.result.eq("Too little data")
    new = table[table.incomplete & table.close_no_prior.eq(1)]
    extra = links[links.key.isin(new.key) & links.distance.le(1.25)].copy()
    if extra.duplicated(["key", "rna"]).any():
        raise ValueError("RNA record repeated")
    extra["first_above"] = extra["first"] > extra.cut
    save("new_pairs.csv", extra, check)
    save("linked_levels.csv", z, check)
    save("linked_rna.csv", links, check)
    save("drugs.csv", table.sort_values("name"), check)
    save("plans.csv", plans(z), check)
    tally = []
    for label, group in [
        ("matched", table),
        ("incomplete", table[table.incomplete]),
        ("RNA matches", table[table.previous_signal]),
    ]:
        row = {
            "scope": label,
            "drugs": len(group),
            "high_pair": group.warning.sum(),
            "high_stronger": group.strong.sum(),
        }
        for c in [
            "two_in_range",
            "missing_pair",
            "no_prior",
            "at_least_two",
            "two_stronger",
            "two_inner",
            *matched.columns,
        ]:
            row[c] = group[c].sum()
        tally.append(row)
    result = pd.DataFrame(tally)
    save("coverage.csv", result, check)
    print(
        STUDY,
        result[
            [
                "drugs",
                "two_in_range",
                "missing_pair",
                "at_least_two",
                "two_stronger",
                "close_pair",
                "close_hits",
            ]
        ].values.tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
