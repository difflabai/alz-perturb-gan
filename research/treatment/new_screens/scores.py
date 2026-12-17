"""Compute plate and aggregate RNA similarities, leaving the drug out of all adjustments."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import BASE, CONTROL, SITES

GROUP = ["site", "stock", "dose"]


def archive(root, site):
    source = np.load(root / (site + ".npz"))
    axis = pd.read_csv(BASE / "repurpose/contrasts.csv.gz", index_col="gene")
    assert len(axis) == 978 and axis.index.is_unique
    keep = source["seen"] > 0
    assert keep.sum() >= 800
    cov = axis[keep].count() / axis.count()
    assert cov.ge(0.8).all()
    return source, axis.loc[keep], keep


def cosine(a, b):
    """Negative centered cosine restricted to observed landmarks in one direction."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean()
    scale = np.linalg.norm(a, axis=1) * np.linalg.norm(b)
    if not (scale > 0).all():
        raise ValueError("constant gene pattern")
    return -(a @ b) / scale


def project(matrix, robust, axis):
    out = {}
    for col in axis:
        y = axis[col].to_numpy()
        usable = np.isfinite(y)
        out[col] = cosine(matrix[:, usable], y[usable])
        if col == "direct":
            out["median"] = cosine(robust[:, usable], y[usable])
            out["rank"] = cosine(
                rankdata(matrix[:, usable], axis=1), rankdata(y[usable])
            )
    df = pd.DataFrame(out)
    assert np.isfinite(df.to_numpy()).all()
    return df


def accepted(w):
    w = w.copy()
    w["reason"] = np.select(
        [
            w.qc.eq("caution"),
            w.studies.eq("") & w.type.ne(CONTROL),
            ~w.producer.isin(["OK", "unreported"]),
            w.reads.lt(100000),
            w.covered.lt(5000),
        ],
        ["chemical caution", "material hold", "producer QC", "low reads", "few probes"],
        default="",
    )
    w["controls"] = (
        (w.type.eq(CONTROL) & w.reason.eq(""))
        .groupby([w.site, w.plate])
        .transform("sum")
    )
    w.loc[(w.controls < 3) & w.reason.eq(""), "reason"] = "few controls"
    return w


def reduce_vectors(vectors, group):
    # Each plate gets one vote irrespective of the number of wells.
    codes, ix = pd.factorize(pd.MultiIndex.from_frame(group), sort=False)
    keep = ~group.duplicated()
    out = np.zeros((len(ix), vectors.shape[1]))
    np.add.at(out, codes, vectors)
    return group[keep].reset_index(drop=True), out / np.bincount(codes)[:, None]


def compare(root, w, mode):
    plates, agg, solvent, coverage = [], [], [], []
    for site in SITES:
        src, axis, keep = archive(root, site)
        coverage.extend(
            [{"site": site, "direction": c, "usable": axis[c].count()} for c in axis]
        )
        # Never read listed wells during calibration, or excluded wells in either phase.
        use = w[
            w.site.eq(site) & w.reason.eq("") & (w.role.eq(CONTROL) | w.stage.eq(mode))
        ].reset_index(drop=True)
        ix = pd.Index(src["codes"]).get_indexer(use.code)
        assert min(ix) >= 0 and use.code.is_unique
        raw = src["small"][ix][:, keep]
        log = np.log2(1 + 1e6 * raw / use.reads.to_numpy()[:, None])
        centered = np.full_like(log, np.nan)
        median = np.full_like(log, np.nan)
        is_ctrl = use.type.eq(CONTROL).to_numpy()
        for members in use.groupby("plate").indices.values():
            controls = members[is_ctrl[members]]
            assert len(controls) >= 3
            ref = log[controls]
            centered[members] = log[members] - ref.mean(axis=0)
            median[members] = log[members] - np.median(ref, axis=0)
            if mode == "development":
                for j, k in enumerate(controls):
                    others = np.delete(ref, j, axis=0)
                    centered[k] = log[k] - others.mean(axis=0)
                    median[k] = log[k] - np.median(others, axis=0)
        if mode == "development":
            ids = use.loc[is_ctrl, ["site", "plate", "code"]].reset_index(drop=True)
            solvent.append(ids.join(project(centered[is_ctrl], median[is_ctrl], axis)))
        drug = use.loc[~is_ctrl, GROUP + ["key", "plate"]]
        g, merged = reduce_vectors(
            np.hstack([centered[~is_ctrl], median[~is_ctrl]]), drug
        )
        plates.append(g.join(project(*np.hsplit(merged, 2), axis)))
        ids, means = reduce_vectors(merged, g.drop(columns="plate"))
        agg.append(ids.join(project(*np.hsplit(means, 2), axis)))
    return (
        pd.concat(plates, ignore_index=True),
        pd.concat(agg, ignore_index=True),
        pd.concat(solvent, ignore_index=True) if solvent else None,
        pd.DataFrame(coverage),
    )


def results(planned, plate, agg):
    """Retain unavailable records. A lone plate has no valid aggregate."""
    group = plate.groupby(GROUP)
    scores = plate.columns[5:]
    n = group.size().rename("observed")
    stats = group[list(scores)].min().add_prefix("min_")
    good = agg.set_index(GROUP).drop(columns="key").reindex(n.index)
    good.loc[n.lt(2)] = np.nan
    df = planned.merge(
        pd.concat([n, stats, good], axis=1).reset_index(),
        on=GROUP,
        how="left",
        validate="1:1",
    )
    df["observed"] = df.observed.fillna(0).astype(int)
    assert (df.observed <= df.planned).all() and (
        df.observed.ge(2) == df.direct.notna()
    ).all()
    return df
