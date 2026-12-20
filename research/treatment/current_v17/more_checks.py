"""Check additional pair eligibility, concentration-specific growth, and every RNA plate."""

import argparse
import json

import numpy as np
import pandas as pd

from more_select import DOSE, LEVEL, OUT, SOURCE, D, cd, exact_rows, locked, put, read
from repeat_checks import independent
from repeat_measures import ALL, CORE
from repeat_open import pair_table
from repeat_test import load


def archive():
    rec = json.loads((OUT / "audit.json").read_text())
    if rec["scores"] != {
        f.name: cd.stamp(f)
        for f in OUT.iterdir()
        if f.is_file() and f.name != "audit.json"
    }:
        raise ValueError("Changed repeat measurements")
    return (
        load("levels"),
        load("plates"),
        read(OUT / "cutoffs.csv").set_index("method").cut,
    )


def external():
    rows = []
    for src, meta, n in [("nci", "parents", 30), ("ctrp", "ct_drugs", 100)]:
        y = read("growth_panels/" + src + ".csv")
        ids = read(
            "growth_panels/" + meta + ".csv", ["key", "inchikey"]
        ).drop_duplicates()
        y = y.merge(ids, how="left", on="key", validate="m:1")
        rows.append(
            y[y.n_ptc.ge(n)].rename(
                columns={"dose": "test_um", "n_ptc": "n", "screen": "source"}
            )
        )
    u = read("growth_transfer/sanger_results.csv.gz")
    u = u[(u.identity == "exact") & (u.control == "NC-1") & u.n.ge(100)].copy()
    if not u.key.eq(u.CHEMBL_ID).all():
        raise ValueError("Wrong IDs")
    rows.append(
        u.rename(
            columns={
                "level": "test_um",
                "INCHI_KEY": "inchikey",
                "A549": "lung_ptc",
                "THP1": "bone_ptc",
            }
        )
    )
    cols = [
        "key",
        "inchikey",
        "source",
        "test_um",
        "n",
        "ptc",
        "net",
        "lung_ptc",
        "bone_ptc",
    ]
    x = pd.concat([q.reindex(columns=cols) for q in rows], ignore_index=True)
    if (
        x[cols[:6]].isna().any().any()
        or (x.test_um <= 0).any()
        or x.duplicated(["key", "source", "test_um"]).any()
    ):
        raise ValueError("Ambiguous growth records")
    return x


def external_check(t, r):
    k = ["key", "inchikey"]
    reg = t[[*k, "name", DOSE]].drop_duplicates()
    if reg.duplicated(LEVEL).any():
        raise ValueError("Duplicate levels")
    x = reg.merge(r, on=k, validate="m:m")
    x["ratio"] = np.maximum(x.test_um / x[DOSE], x[DOSE] / x.test_um)
    x = x.loc[x.ratio.le(2)].sort_values(
        [*LEVEL, "source", "ratio", "test_um"], ignore_index=True
    )
    x["nearest"] = ~x.duplicated([*LEVEL, "source"])
    x["warning"] = x.ptc < 80
    x["net_low"] = np.where(x.net.isna(), np.nan, x.net.lt(80).astype(float))
    return x


def all_pairs(t):
    keep = [
        *LEVEL,
        "name",
        "inchikey",
        "peak",
        "plates",
        "growth",
        "anchor",
        "panel",
        "A549",
        "joint_mean",
        "joint_repeat",
        "vehicle",
        "any_outside_warning",
        "outside_sources",
        "outside_nearest_warning",
        "direct",
        "generated",
        "min_direct",
        "min_generated",
    ]
    v = t[keep]
    y = v.merge(
        v,
        on=["key", "name", "inchikey", "peak"],
        suffixes=("_low", "_high"),
        validate="m:m",
    )
    x = y.loc[y.pert_dose_high.ge(2 * y.pert_dose_low)].copy()
    for name in ["joint_mean", "joint_repeat", "vehicle"]:
        x[name] = x[name + "_low"] & x[name + "_high"]
    x["warning"] = x.growth_low.eq("warning") | x.growth_high.eq("warning")
    x["growth_seen"] = x.growth_high.ne("unknown") & x.growth_low.ne("unknown")
    x["shared_anchor"] = x.anchor_high.notna() & np.isclose(x.anchor_high, x.anchor_low)
    x["growth_clear"] = (
        x.growth_low.eq("clear") & x.growth_high.eq("clear") & ~x.shared_anchor
    )
    x["external_flag"] = x.any_outside_warning_low | x.any_outside_warning_high
    x["both_sources"] = x.outside_sources_high.gt(0) & x.outside_sources_low.gt(0)
    x["follow"] = x.vehicle & x.growth_clear
    return x.sort_values(
        ["key", "pert_dose_high", "pert_dose_low"],
        ascending=[True, False, False],
        ignore_index=True,
    )


def both_checks(t, z):
    x = t.reset_index(drop=True)
    q = z[z.nearest].copy()
    both = ["key", "source"]
    c = q.merge(q, on=both, suffixes=("_low", "_high"))
    c = c[c.pert_dose_high.ge(2 * c.pert_dose_low)].copy()
    c["shared"] = np.isclose(c.test_um_high, c.test_um_low)
    c["supports"] = ~(c.shared | c.warning_low | c.warning_high)
    cols = ["key", "pert_dose_low", "pert_dose_high"]
    flags = c.groupby(cols).agg(
        common=("source", "size"), independent=("supports", "sum")
    )
    x = x.merge(flags, on=cols, how="left", validate="1:1")
    x[["common", "independent"]] = x[["common", "independent"]].fillna(0).astype(int)
    if (x.common.gt(0) & ~x.both_sources).any():
        raise ValueError("Missing comparison")
    x["external_clear"] = x.independent.gt(0) & ~x.external_flag
    x["supported"] = x.follow & x.external_clear
    x["no_warning_either"] = ~(x.warning | x.external_flag)
    return x, c[
        cols
        + [
            "source",
            "test_um_low",
            "test_um_high",
            "ptc_low",
            "ptc_high",
            "shared",
            "supports",
        ]
    ].sort_values([*cols, "source"], ignore_index=True)


def summary(x, name):
    return [
        {
            "scope": name,
            "condition": label,
            "pairs": int(mask.sum()),
            "drugs": int(x.loc[mask, "key"].nunique()),
        }
        for label, mask in [
            ("all", x.key.notna()),
            ("both averages", x.joint_mean),
            ("every plate", x.joint_repeat),
            ("vehicle", x.vehicle),
            ("growth at both", x.growth_seen),
            ("same growth anchor", x.shared_anchor),
            ("growth flag", x.warning),
            ("clear growth", x.growth_clear),
            ("external nearby flag", x.external_flag),
            ("common external screen", x.common.gt(0)),
            ("two independent external levels", x.external_clear),
            ("two sources clear", x.growth_clear & x.external_clear),
            ("average plus growth", x.joint_mean & x.growth_clear),
            (
                "average plus two sources",
                x.joint_mean & x.growth_clear & x.external_clear,
            ),
            ("every plate and no warning seen", x.vehicle & x.no_warning_either),
            ("eligible", x.follow),
            ("including external", x.supported),
        ]
    ]


def setup(check):
    selected = locked()
    z, p, cut = archive()
    # Preserve the primary experiment's choices. Copy the measured rows, replace choice flags.
    labels = selected[LEVEL + ["high", "low"]]
    t = (
        exact_rows(z)
        .drop(columns=["high", "low"])
        .merge(labels, on=LEVEL, how="left", validate="1:1")
    )
    t[["high", "low"]] = t[["high", "low"]].fillna(0).astype(int)
    selected_pair = pair_table(t)
    fixed = load("exposure")
    old = fixed[fixed.replicated].set_index("key").sort_index()
    recheck = selected_pair.set_index("key").loc[old.index]
    pd.testing.assert_frame_equal(recheck, old, check_exact=True, check_dtype=False)
    report = independent(t, p, selected_pair, cut)
    report["added"] = ~report.key.isin(old.index)
    if not report.replicated.all():
        raise ValueError("Insufficient plate coverage")
    t["joint_mean"] = t.direct_average & t.generated_average
    t["joint_repeat"] = t.direct_repeat & t.generated_repeat
    t["vehicle"] = t.joint_repeat & t.direct_adjusted & t.generated_adjusted
    y = external_check(t, external())
    for label, mask in [
        ("outside_sources", y.nearest),
        ("any_outside_warning", y.warning),
        ("outside_nearest_warning", y.warning & y.nearest),
    ]:
        num = y.loc[mask].groupby(LEVEL).size().rename(label)
        t = t.join(num, on=LEVEL)
        t[label] = (
            t[label].fillna(0).astype(int if label == "outside_sources" else bool)
        )
    pairs, screens = both_checks(all_pairs(t), y)
    pairs["selected"] = ~pairs.duplicated("key")
    pairs["added"] = ~pairs.key.isin(old.index)
    picked = pairs[pairs.selected].copy()
    u = report.set_index("key", verify_integrity=True).loc[picked.key].reset_index()
    for a, b in [
        ("high_pert_dose", "pert_dose_high"),
        ("low_pert_dose", "pert_dose_low"),
        ("joint_average", "joint_mean"),
        ("joint_repeat", "joint_repeat"),
        ("vehicle", "vehicle"),
        ("growth_clear", "growth_clear"),
        ("follow", "follow"),
        ("added", "added"),
    ]:
        np.testing.assert_array_equal(u[a], picked[b])
    if len(report) != len(picked):
        raise ValueError("Selection differs")
    stats = []
    for label, tbl in [
        ("fixed", picked[~picked.added]),
        ("added", picked[picked.added]),
        ("recovered", picked),
        ("every pair", pairs),
    ]:
        stats += summary(tbl, label)
    files = [
        ("eligible.csv.gz", t),
        ("external.csv", y),
        ("external_pairs.csv.gz", screens),
        ("every.csv.gz", pairs),
        ("chosen.csv", picked),
        ("coverage.csv", pd.DataFrame(stats)),
        ("observed.csv.gz", report),
    ]
    for name, v in files:
        put(name, v, check)
    print(
        D,
        len(t),
        len(pairs),
        len(report),
        int(picked.added.sum()),
        int(t.any_outside_warning.sum()),
        pairs[pairs.vehicle].name.unique(),
        flush=True,
    )
    return report, cut


def evaluate(check):
    from more_cell import frozen, panel
    from repeat_measures import material, scores
    from repeat_test import join_pairs, metrics

    t = panel()
    raw = frozen()
    np.testing.assert_array_equal(t.tag, raw.index)
    a = read(SOURCE / "observed.csv.gz")
    cut = read(OUT / "cutoffs.csv").set_index("method").cut
    _, directions = material()
    z = (
        t[LEVEL + ["name", "tag", "side", "added"]]
        .reset_index(drop=True)
        .join(scores(raw.to_numpy(), raw.columns, directions))
    )
    seen = read(OUT / "cell_scores.csv")
    shared = z.merge(seen, on=LEVEL, suffixes=("_new", "_old"), validate="1:1")
    if len(shared) != int(t.prior_tag.notna().sum()):
        raise ValueError("Shared levels disagree")
    for name in ALL:
        np.testing.assert_allclose(
            shared[name + "_new"], shared[name + "_old"], atol=1e-12, rtol=0
        )
    joined = join_pairs(z, a)
    cols = {k: "first_" + k for k in CORE[:4]}
    cols.update({"CellGemma " + k: "cell_" + k for k in CORE[:4]})
    out = []
    for name, q in [
        ("recovered", joined),
        ("added", joined[joined.added]),
        ("distinct", joined[~joined.shared_plate]),
    ]:
        if len(q) < 2:
            continue
        b = metrics(q, cols, {"direct": "later_direct"}, cut)
        b["scope"] = name
        out.append(b)
    for k, f in cols.items():
        joined[k + " rank"] = (
            joined[f].rank(method="first", ascending=False).astype(int)
        )
    for name, tab in [
        ("predictions.csv", z),
        ("performance.csv", pd.concat(out, ignore_index=True)),
        (
            "review.csv",
            joined[
                [
                    "key",
                    "name",
                    "high_pert_dose",
                    "low_pert_dose",
                    "added",
                    "shared_plate",
                    "later_pass",
                    "joint_repeat",
                    "growth_clear",
                    "follow",
                    *[k + " rank" for k in cols],
                ]
            ],
        ),
    ]:
        put(name, tab, check)
    print(D, len(joined), joined.added.sum(), joined.later_pass.sum(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--cell", action="store_true")
    args = p.parse_args()
    setup(args.check)
    if args.cell:
        evaluate(args.check)
