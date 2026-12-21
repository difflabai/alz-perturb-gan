"""Verify the registered interpretation of the original assay after choices are frozen."""

import numpy as np

from iteration_scope import local_imports, require_local

with local_imports():
    import calibration_fit as fit
    from calibration_core import HERE, ROOT, read
require_local(fit)

SOURCES = [HERE / "treated/neural_doses.csv", ROOT / "neural/exposure.csv"]


def read_assay(t):
    assay = read(SOURCES[0])
    cols = ["plate", "drug", "inchikey"]
    left = t.drop_duplicates("id").rename(
        columns={"name": "drug", "block": "plate", "key": "inchikey"}
    )
    x = left[["id", *cols]]
    q = assay[
        (assay.comparison == "common")
        & (assay.panel == "all")
        & (assay.method == "direct")
    ]
    fields = ["medicine", "identity", "genes", "low_uM", "high_uM", "low_n", "high_n"]
    scores = ["low", "high", "well_low", "well_high", "both", "every"]
    for k in ["shared", "split"]:
        right = q[q.controls.eq(k)][cols + fields + scores]
        if not right.both.equals(
            right.low.gt(0) & right.high.gt(0)
        ) or not right.every.equals(right.well_low.gt(0) & right.well_high.gt(0)):
            raise ValueError("Changed neural labels")
        x = x.merge(
            right.rename(columns={v: k + "_" + v for v in scores}),
            on=cols + ([] if k == "shared" else fields),
            validate="1:1",
        )
    if (
        len(x) != len(left)
        or not x.low_uM.eq(1).all()
        or not x.high_uM.eq(10).all()
        or x[["low_n", "high_n"]].min().min() < 3
    ):
        raise ValueError("Missing compound or changed dose")
    h = read(SOURCES[1])
    if h.duplicated(["plate", "drug", "source"]).any():
        raise ValueError("Multiple limits")
    exp = (
        h.pivot(index=["plate", "drug"], columns="source", values="limit_uM")
        .add_prefix("limit_")
        .reset_index()
    )
    x = x.merge(exp, on=["plate", "drug"], how="left", validate="1:1")
    return x.assign(
        target=np.minimum(x.shared_low, x.shared_high),
        outcome=np.where(x.shared_both, "pass", "fail"),
    )


def observations(t):
    labels = read_assay(t)
    if (
        set(t.id) != set(labels.id)
        or not labels.id.is_unique
        or not np.isfinite(labels.target).all()
        or not labels.outcome.isin(["pass", "fail", "unknown"]).all()
    ):
        raise ValueError("Lost or missing assessment")
    return labels


if __name__ == "__main__":
    labels = observations(fit.frozen()[0])
    print(labels.outcome.value_counts())
