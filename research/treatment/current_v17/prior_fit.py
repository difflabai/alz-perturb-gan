"""Refit each predictor without any substance related to a reserved compound."""

import argparse
import json

import numpy as np

import prior_use as roster
from iteration_scope import local_imports, require_local
from prior_use import HERE, K, P, read, save, stamp

with local_imports():
    import iteration_fit as fit
    from iteration_fit import it
    from three_base import D, table

data = fit.data
features = data.FEATURES
require_local(roster, fit, data, it, fit.old, fit.old.r)
JOBS = {
    "quarter": (0.25, False),
    "half": (0.5, False),
    "all": (1.0, False),
    "shuffled": (1.0, True),
}
BANK = P / "inputs.json"
COMPONENTS = [
    roster.ROSTER,
    HERE / "prior_fit.py",
    HERE / "component_data.py",
    HERE / "recheck_fit.py",
    HERE / "warning_model.py",
    K / "panel.json",
    K / "tokens.csv",
    K / "vectors.npz",
    K / "first.csv.gz",
    K / "later.csv.gz",
    HERE / "components/inputs.json",
]


def train_rows(allowed, fraction):
    if fraction not in (0.25, 0.5, 1.0):
        raise ValueError("Unexpected fraction")
    full = allowed[allowed.training]
    ids = []
    for k in range(4):
        h = full[full.fold.eq(k)]
        order = np.unique(h.order)
        if len(order) < 2:
            raise ValueError("Need families in every group")
        at = order[int(np.ceil(fraction * len(order))) - 1]
        ids.extend(h.index[h.order.le(at)])
    tr = np.array(sorted(ids))
    te = np.flatnonzero(allowed.held)
    if (
        len(set(allowed.family.iloc[tr]) & set(allowed.family.iloc[te]))
        or (set(tr) & set(te))
        or set(allowed.iloc[tr].fold) != set(range(4))
        or set(tr) != set(full.index[full.family.isin(allowed.family.iloc[tr])])
    ):
        raise ValueError("Family or order leak")
    return tr, te


def prepared():
    candidates, allowed = roster.frozen()
    t, a, q = fit.old.r.chem.frozen()
    if (
        not t[["key", "family", "fold", "order"]].equals(
            allowed[["key", "family", "fold", "order"]]
        )
        or json.loads((K / "panel.json").read_text()) != fit.old.r.receipt()
    ):
        raise ValueError("Wrong trial roster")
    x = (
        table(K / "first.csv.gz", dtype={"cid": str})
        .set_index("sid", verify_integrity=True)
        .loc[t.sid]
        .reset_index()
    )
    st = data.prepare(t, a, q, x)
    static = x[data.HEAD + data.CROSS].to_numpy(float)
    if (
        not np.array_equal(t.key[allowed.held], candidates.key)
        or np.isinf(static).any()
        or len(features) != 16
        or data.LATER != fit.old.r.ids.AIDS[D][1:]
    ):
        raise ValueError("Unexpected inputs")
    return t, st, static, allowed


def targets(t, train):
    # Decode later calls only on identities eligible for fitting.
    lookup = t.sid.iloc[train]
    r = read(K / "later.csv.gz", usecols=["sid", "aid", "call"])
    rows = r[r.sid.isin(lookup)]
    calls = rows.pivot(index="sid", columns="aid", values="call").loc[
        lookup, data.LATER
    ]
    if not calls.isin([data.YES, data.NO, data.OPEN]).all().all():
        raise ValueError("Missing training call")
    y = np.array([data.ids.calls.require(list(row)) for row in calls.to_numpy()])
    lab = np.column_stack([y == data.YES, calls.eq(data.YES), y != data.OPEN])
    if not np.array_equal(lab[:, 0], lab[:, 1:-1].all(1)):
        raise ValueError("Invalid training targets")
    return lab


def job_inputs(t, allowed, job):
    f, shuffle = JOBS[job]
    tr, te = train_rows(allowed, f)
    labs = targets(t, tr)
    if shuffle:
        labs = data.scramble(t.fold.iloc[tr].to_numpy(), labs, 4)
    return tr, te, labs


def path(job):
    if job not in JOBS:
        raise ValueError("Unknown training size")
    return P / ("inputs-" + job + ".csv.gz")


def verify_rows(q, t, tr, te):
    for flag, ix in [(True, tr), (False, te)]:
        sub = q[q.training.eq(flag)]
        if not np.array_equal(sub.idx, ix) or not np.array_equal(
            sub.key, t.key.iloc[ix]
        ):
            raise ValueError("Misaligned inputs")
    if (
        len(q) != len(tr) + len(te)
        or not q.key.is_unique
        or not np.isfinite(q[data.SINGLE].to_numpy()).all()
        or set(q.key) != set(t.iloc[np.r_[tr, te]].key)
    ):
        raise ValueError("Incomplete inputs")


def receipt():
    return {str(p.relative_to(HERE)): stamp(p) for p in [*COMPONENTS, *map(path, JOBS)]}


def ranking_rows(t, allowed, job):
    tr, te, labs = job_inputs(t, allowed, job)
    u = read(path(job))
    verify_rows(u, t, tr, te)
    a = u[u.training]
    b = u[~u.training]
    X = a[features].to_numpy(float)
    Z = b[features].to_numpy(float)
    return (
        (
            it.m.midrank(X, X),
            t.fold.iloc[tr].to_numpy(),
            t.family.iloc[tr].to_numpy(),
            labs[:, 0],
        ),
        it.m.midrank(X, Z),
        b.reset_index(drop=True),
    )


def run(check):
    t, study, static, allowed = prepared()
    for job in JOBS:
        tr, te, labs = job_inputs(t, allowed, job)
        print(
            D,
            job,
            len(tr),
            len(set(study.family[tr])),
            len(te),
            labs[:, 0].sum(),
            flush=True,
        )
        q = data.one(t, study, static, tr, te, labs)
        verify_rows(q, t, tr, te)
        save(path(job), q, check)
    save(BANK, receipt(), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
