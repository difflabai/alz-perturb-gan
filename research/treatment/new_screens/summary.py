"""Report comparisons under the predeclared rules. No missing reading counts as a pass."""

import argparse

import numpy as np
import pandas as pd

from common import emit, read
from design import match_panel
from measure import verify


def levels():
    data = read("levels.csv.gz")
    for k in [
        "direct",
        "separate",
        "old_direct",
        "old_separate",
        "control_plates",
        "free_peak_min_uM",
        "free_peak_max_uM",
    ]:
        data[k] = pd.to_numeric(data[k], errors="coerce")
    data["old_positive"] = data.old_strict_hit.astype(str).eq("True")
    return data


def growth():
    rows = []
    for f in ["prism", "nci", "earlier", "ctrp", "image", "activity"]:
        if f == "image":
            d = read("../image_counts/all_levels.csv")
            d = d.assign(dose=d.level, screen="image counts", ptc=d.ratio * 100)
        elif f == "activity":
            d = read("../outside_growth/lines.csv.gz")
            d = d.assign(dose=d.level, screen="activity " + d.cell, ptc=d.activity)
        else:
            d = read("../growth_panels/" + f + ".csv")
            if f == "prism":
                d = d.assign(
                    dose=d.anchor,
                    screen="PRISM",
                    ptc=pd.to_numeric(d.panel, errors="coerce") * 100,
                )
        v = pd.to_numeric(d.ptc, errors="coerce")
        rows.append(
            d[["key", "dose", "screen"]].assign(
                readout=v,
                scale="native" if f == "activity" else "percent",
                warning=v.lt(-20 if f == "activity" else 80),
            )
        )
    out = pd.concat(rows, ignore_index=True).dropna()
    return out[out.dose.gt(0)]


def nearby(x):
    cols = [
        "id",
        "key",
        "name",
        "site",
        "stock",
        "dose",
        "within",
        "pass_direct",
        "pass_separate",
    ]
    g = growth().rename(columns={"dose": "measured"})
    z = x[x.dose.le(10) & (x.pass_direct | x.pass_separate)][cols].merge(
        g, on="key", how="left"
    )
    z["fold"] = np.maximum(z.measured / z.dose, z.dose / z.measured)
    z["nearby"] = z.fold.le(2)
    z["near_warning"] = z.nearby & z.warning.eq(True)
    return z.sort_values(["id", "screen", "fold", "measured"]).drop_duplicates(
        ["id", "screen"]
    )


def pair_results(x):
    p = read("pairs.csv")
    d = x.set_index("id")
    rows = []
    flags = [k for k in x if k.startswith("pass_")] + [
        "agree",
        "same_level",
        "same_replicated",
        "old_positive",
    ]
    for r in p.itertuples(index=False):
        dd = d.loc[[i for i in [r.h1, r.h2, r.l1, r.l2] if i]]
        assert dd.key.eq(r.key).all() and dd.dtxsid.eq(r.dtxsid).all()
        assert dd.dose.max() <= r.ceiling + 1e-10
        if r.rule == "lower":
            assert dd.within.all()
        for col in ("high", "low"):
            assert (
                getattr(r, col + "1")
                == dd.dose.iloc[0 if col == "high" else len(dd) // 2]
            )
            if r.h2:
                assert (
                    float(getattr(r, col + "2"))
                    == dd.dose.iloc[1 if col == "high" else 3]
                )
        full = dd.eligible.all()
        z = dd.iloc[0]
        rows.append(
            dict(
                **r._asdict(),
                name=z["name"],
                result=z.result,
                earlier_gap=z.gap,
                missing_before=z.result == "Too little data",
                same_stock=r.stock1 == r.stock2,
                planned=len(dd),
                usable=int(dd.eligible.sum()),
                complete=full,
                all_plates=(dd.observed == dd.planned).all(),
                hits=int(dd.pass_direct.sum()),
                old_matches=int(dd.same_level.sum()),
                weakest=dd.direct.min() if full else np.nan,
                **{k: dd[k].all() for k in flags},
            )
        )
    return pd.DataFrame(rows)


def flow(pairs):
    rows = []
    for (label, rule), g in pairs.groupby(["panel", "rule"]):
        for selection, mask in [("all", g.key.ne("")), ("missing", g.missing_before)]:
            z = g[mask]
            assert z.key.is_unique
            rows.append(
                dict(
                    panel=label,
                    rule=rule,
                    group=selection,
                    planned=len(z),
                    complete=int(z.complete.sum()),
                    all_plates=int(z.all_plates.sum()),
                    same_stock=int(z.same_stock.sum()),
                    with_hit=int(z.hits.gt(0).sum()),
                    single_hits=int(z.hits.sum()),
                    readings=int(z.usable.sum()),
                    one_original=int(z.old_matches.gt(0).sum()),
                    all_original=int(z.same_level.sum()),
                    replicated_original=int(z.same_replicated.sum()),
                    **{
                        k: int(z[k].sum())
                        for k in z
                        if k.startswith("pass_") or k == "agree"
                    },
                )
            )
    return pd.DataFrame(rows)


def signals(x):
    rows = []
    sheets = read("samples.csv.gz")
    accepted = sheets[sheets.stage.eq("listed") & sheets.reason.eq("")]
    for site, a in x.groupby("site"):
        for view, b in [
            ("stated", a[a.specified & a.dose.le(10)]),
            ("within", a[a.specified & a.within]),
            ("lower labels", a[~a.specified & a.dose.lt(0.1)]),
        ]:
            if not len(b):
                continue
            g = b[b.eligible]
            selected = accepted[accepted.site.eq(site)].merge(
                g[["stock", "dose"]], on=["stock", "dose"], validate="m:1"
            )
            rows.append(
                dict(
                    site=site,
                    view=view,
                    cells=selected.line.nunique(),
                    plates=selected.plate.nunique(),
                    planned=len(b),
                    readings=len(g),
                    drugs=g.key.nunique(),
                    missing=g.loc[g.result.eq("Too little data"), "key"].nunique(),
                    doses=len(g.drop_duplicates(["key", "dose"])),
                    wells=len(selected),
                    control_plate_fraction=g.control_plates.mean(),
                    drug_plate_fraction=g.plate_component.mean(),
                    hits=int(g.pass_direct.sum()),
                    agreement=int(g.agree.sum()),
                    original=g.same_replicated.sum(),
                    original_pass=int((g.same_replicated & g.old_positive).sum()),
                    both=int((g.pass_direct & g.old_positive).sum()),
                    **{k: int(g[k].sum()) for k in g if k.startswith("pass_")},
                )
            )
    return pd.DataFrame(rows)


def concordance(x):
    def measure(label, y):
        out = []
        for scope, v in [
            ("all", y),
            ("within", y[y.within]),
            ("exact 10", y[y.dose.eq(10)]),
        ]:
            z = v[v.ok]
            if not len(v):
                continue
            out.append(
                {
                    "match": label,
                    "scope": scope,
                    "planned": len(v),
                    "complete": len(z),
                    "drugs": z.key.nunique(),
                    "missing": z[z.result.eq("Too little data")].key.nunique(),
                    "both": (z.a & z.b).sum(),
                    "only_left": (z.a & ~z.b).sum(),
                    "only_right": (~z.a & z.b).sum(),
                    "neither": (~z.a & ~z.b).sum(),
                    "spearman": z.x.corr(z.y, method="spearman")
                    if len(z) > 2
                    else np.nan,
                }
            )
        return out

    rows = []
    for panel in ["paired", "liver"]:
        joined = match_panel(x, panel).drop_duplicates(["key", "high"])
        a = x.set_index("id").loc[joined.id1].reset_index(drop=True)
        b = x.set_index("id").loc[joined.id2].reset_index(drop=True)
        assert a.key.equals(b.key) and a.dose.equals(b.dose)
        rows.extend(
            measure(
                panel,
                a.assign(
                    x=a.direct,
                    y=b.direct,
                    a=a.pass_direct,
                    b=b.pass_direct,
                    ok=a.eligible & b.eligible,
                ),
            )
        )
    for site, g in x[x.specified & x.dose.le(10) & x.same_level].groupby("site"):
        z = g.sort_values(["series", "stock"], ascending=[False, True]).drop_duplicates(
            ["key", "dose"]
        )
        rows.extend(
            measure(
                site + " vs original",
                z.assign(
                    x=z.direct,
                    y=z.old_direct,
                    a=z.pass_direct,
                    b=z.old_positive,
                    ok=z.eligible & z.same_replicated,
                ),
            )
        )
    return pd.DataFrame(rows)


def run(check):
    verify()
    x = levels()
    pairs = pair_results(x)
    for file, g in [
        ("comparisons.csv.gz", pairs),
        ("flow.csv", flow(pairs)),
        ("signals.csv", signals(x)),
        ("agreement.csv", concordance(x)),
        ("nearby.csv", nearby(x)),
    ]:
        emit(file, g, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
