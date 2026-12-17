"""Check how well the image counts confirm frozen warnings."""

import argparse

import numpy as np
import pandas as pd

from extract_counts import summarize
from image_common import HERE, MODEL, SHIFT, K, load_panel, read, save
from rank_images import META, SIZES, picks, verify

FLAGS = [
    "warning",
    "warning70",
    "every",
    "adjusted",
    "three",
    "both_batches",
    "away_rows",
    "interior",
    "strong",
    "strong_inner",
    "relative",
]
MAIN = [m + s for m in (MODEL, SHIFT) for s in ("", " repeat")]


def outcome(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if not np.isin(a, [-1, 0, 1]).all() or not np.isin(b, [-1, 0, 1]).all():
        raise ValueError("Unknown warning code")
    return np.where((a == 0) | (b == 0), 0, np.where((a == 1) & (b == 1), 1, -1))


def sensitivity(w):
    x = w.copy()
    x["row"] = x.well.str[0]
    x["col"] = x.well.str[1:].astype(int)
    # The same positions are reused on technical repeats.
    if x.duplicated(["key", "plate", "step"]).any() or not (x.position == x.step).all():
        raise ValueError("Wrong repeat locations")
    ids = ["key", "step"]
    if (x.groupby(ids).well.nunique() > 1).any():
        raise ValueError("Well position changed")
    wells = x.groupby(ids).agg(
        address=("well", "first"), row=("row", "first"), col=("col", "first")
    )
    agg = summarize(x).join(wells, on=ids, validate="1:1")
    batch = (
        x.groupby([*ids, "batch"])
        .ratio.median()
        .groupby(level=ids)
        .agg(["count", "max"])
    )
    batch["both_batches"] = np.where(
        batch["count"].lt(2), -1, batch["max"].lt(0.8).astype(int)
    )
    agg = agg.join(batch["both_batches"], on=ids, validate="1:1")
    outer = agg.row.isin(["A", "P"])
    edge = agg.col.isin([1, 24])
    agg["away_rows"] = agg.warning.mask(outer, -1)
    agg["interior"] = agg.warning.mask(outer | edge, -1)
    # Ineligible levels cannot be affirmative stronger warnings.
    agg["strong"] = (
        ~outer
        & agg[["warning", "every", "both_batches", "warning70", "adjusted", "three"]]
        .eq(1)
        .all(axis=1)
    ).astype(int)
    agg["strong_inner"] = agg.strong.mask(edge, 0)
    full = x.pivot(index=["key", "plate"], columns="step", values="cells")
    base = (full[4] + full[5]) / 2
    norm = full[[0, 1]].div(base.where(base.gt(0)), axis=0).stack().rename("frac")
    by = norm.groupby(level=ids)
    rel = by.agg(["count", "median"])
    rel["relative"] = np.where(
        rel["count"].ge(2),
        (
            (rel["median"] < 0.8)
            & (2 * norm.lt(0.8).groupby(level=ids).sum() > rel["count"])
        ).astype(int),
        -1,
    )
    agg = agg.join(rel.relative, on=ids, validate="1:1")
    agg["relative"] = agg.relative.fillna(-1).astype(int)
    return agg


def pairs(agg):
    x, y = [agg[agg.step.eq(j)].set_index("key") for j in (0, 1)]
    if not x.index.equals(y.index) or not x.index.is_unique or not x.row.equals(y.row):
        raise ValueError("Two levels needed")
    vals = x[["row", "col"]].copy()
    for f in FLAGS:
        vals[f] = outcome(x[f], y[f])
    vals["high"] = x.ratio
    vals["next"] = y.ratio
    vals["margin"] = np.clip(1 - np.maximum(vals.high, vals.next), -1, 1)
    vals["margin"] = vals.margin.mask(vals.warning.lt(0))
    return vals


def controls(check):
    ctrl = read(HERE / "controls.csv.gz")
    t = ctrl.assign(flag=ctrl.ratio.lt(0.8))
    qc = (
        t.groupby("sample_id")
        .agg(
            n=("cells", "size"),
            plates=("plate", "nunique"),
            median=("ratio", "median"),
            single=("flag", "sum"),
        )
        .reset_index()
    )
    save("control_summary.csv", qc, check)
    z = ctrl.loc[ctrl.sample_id.eq("DMSO")].copy()
    z["key"] = z.layout + "-" + z.well.str[0]
    z["step"] = z.position
    # Position numbers carry no concentration meaning for the solvents.
    z["level"] = z.step
    both = pairs(sensitivity(z))
    if len(both) != 112 or both.warning.sum() != 7:
        raise ValueError("Solvent check changed")
    save("blanks.csv", both.reset_index(), check)
    return both


def panel(check):
    verify()
    controls(check)
    ref = load_panel()
    h = ref[ref.role.ne("development")][
        ["key", "name", "family", "role", "sample_id", "layout"]
    ]
    z = read(HERE / "listed_wells.csv.gz")
    if set(z.key) != set(h.key):
        raise ValueError("Not the listed panel")
    a = sensitivity(z)
    pd.testing.assert_frame_equal(
        a[read(HERE / "listed.csv").columns],
        read(HERE / "listed.csv"),
        check_exact=True,
        check_dtype=False,
    )
    x = h.join(pairs(a), on="key", validate="1:1")
    save("all_levels.csv", a, check)
    save("all_drugs.csv", x, check)
    return x


def ap(scores, y):
    # Threshold-grouped average precision, invariant to order within ties.
    t = (
        pd.DataFrame({"score": scores, "label": y})
        .groupby("score", sort=True)
        .label.agg(["size", "sum"])
        .iloc[::-1]
    )
    if t["sum"].sum() == 0:
        return np.nan
    return ((t["sum"].cumsum() / t["size"].cumsum()) * t["sum"]).sum() / t["sum"].sum()


def reweight(h, group, selected):
    ids, labels = pd.factorize(h[group], sort=True)
    rng = np.random.default_rng(20261217)
    w = rng.exponential(size=(5000, len(labels)))
    y = h.warning.values
    draws = {}
    for name, take in selected.items():
        m = w[:, ids[take]]
        draws[name] = m @ y[take] / m.sum(axis=1)
    return draws


def summary(t):
    return {f: int(t[f].eq(1).sum()) for f in FLAGS} | {
        f + "_unknown": int(t[f].eq(-1).sum()) for f in FLAGS
    }


def rho(score, outcome):
    return score.rank().corr(outcome.rank()) if score.nunique() > 1 else np.nan


def assess(x, check):
    scores = read(HERE / "scores.csv.gz")
    cols = scores.columns[len(META) :]
    scored = scores.merge(x[["key", *FLAGS, "margin"]], on="key", validate="1:1")
    if (
        not scores.key.equals(scored.key)
        or scored.warning.lt(0).any()
        or len(scored) != 310
    ):
        raise ValueError(
            "Incomplete high panel. Report bounds before using complete-case comparisons."
        )
    full = read(HERE / "picks.csv")
    curve = read(HERE / "curves.csv.gz").merge(
        x[["key", "warning", "margin"]], on="key", validate="m:1"
    )
    results = []
    contrasts = []
    growth = []
    populations = [
        dict(
            scope="all listed",
            n=len(x),
            families=x.family.nunique(),
            layouts=x.layout.nunique(),
            **summary(x),
        )
    ]
    for scope, t in [
        ("all", scored),
        ("no prior", scored[~scored.prior]),
        ("with prior", scored[scored.prior]),
    ]:
        h = t.reset_index(drop=True)
        populations.append(
            dict(
                scope=scope,
                n=len(t),
                families=t.family.nunique(),
                layouts=t.layout.nunique(),
                **summary(h),
            )
        )
        if scope == "with prior":
            continue
        selected = {}
        for name in cols:
            idx = picks(h[name].to_numpy())
            chosen = h.iloc[idx]
            selected[name] = idx
            if (
                full.key[full.scope.eq(scope) & full.method.eq(name)].tolist()
                != chosen.key.tolist()
            ):
                raise ValueError("List changed")
            results.append(
                dict(
                    scope=scope,
                    method=name,
                    n=len(h),
                    families=chosen.family.nunique(),
                    layouts=chosen.layout.nunique(),
                    with_prior=chosen.prior.sum(),
                    **summary(chosen),
                    mean_margin=chosen.margin.mean(),
                    spearman=rho(h[name], h.margin),
                    average_precision=ap(h[name], h.warning),
                    uniform_expected=K * h.warning.mean(),
                )
            )
        draws = [reweight(h, block, selected) for block in ("family", "layout")]
        for model in MAIN:
            for name in cols:
                if name == model:
                    continue
                a, b = selected[model], selected[name]
                gain = int(h.warning.iloc[a].sum() - h.warning.iloc[b].sum())
                bounds = [
                    np.quantile(q[model] - q[name], [0.025, 0.975]) for q in draws
                ]
                needed = not name.startswith(MODEL) or "Measured substitute" in name
                contrasts.append(
                    {
                        "scope": scope,
                        "model": model,
                        "other": name,
                        "shared": len(set(a) & set(b)),
                        "gain": gain,
                        "low_family": bounds[0][0],
                        "high_family": bounds[0][1],
                        "low_layout": bounds[1][0],
                        "high_layout": bounds[1][1],
                        "required": needed,
                        "cleared": (gain >= 2 and min(z[0] for z in bounds) > 0),
                    }
                )
        for size in SIZES:
            v = curve[curve["size"].eq(size) & curve.key.isin(h.key)].reset_index(
                drop=True
            )
            if not h.key.equals(v.key):
                raise ValueError("Different eligibility")
            for name in curve.columns[len(META) : -3]:
                growth.append(
                    {
                        "scope": scope,
                        "size": size,
                        "method": name,
                        "n": len(v),
                        "warnings": v.warning.iloc[picks(v[name].to_numpy())].sum(),
                        "rho": rho(v[name], v.margin),
                        "average_precision": ap(v[name], v.warning),
                    }
                )
    report = pd.DataFrame(results)
    paired = pd.DataFrame(contrasts)
    save("populations.csv", pd.DataFrame(populations), check)
    save("methods.csv", report, check)
    save("comparisons.csv", paired, check)
    save("learning.csv", pd.DataFrame(growth), check)
    save(
        "selected.csv",
        full.merge(
            x[["key", *FLAGS, "high", "next", "margin"]], on="key", validate="m:1"
        ),
        check,
    )
    print(
        "Image pairs",
        len(x),
        "warnings",
        x.warning.sum(),
        "stronger",
        x.strong.sum(),
        "methods",
        len(cols),
    )
    for name in MAIN:
        print(
            name,
            report.loc[report.method.eq(name), ["warning", "strong"]].values.tolist(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    assess(panel(args.check), args.check)
