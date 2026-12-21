"""Explain absent scores without treating a related structure as the same drug."""

import argparse
import sys

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import inverse_model as net
    import inverse_rank as r
    from calibration_core import HERE, ROOT, D, emit, read, stamp
    from inverse_model import P
require_local(net, r)


def reason(key, ids, raw, lib, names):
    exact = lib.loc[lib.key.eq(key), "pert_id"]
    if len(exact):
        return "No output class" if not exact.isin(ids).any() else "Mapped"
    direct = raw.loc[raw.inchi_key.eq(key), "pert_id"]
    if len(direct):
        return "Unresolved parent" if direct.isin(ids).any() else "No output class"
    if len(names):
        return "Connectivity only"
    return "Absent or unresolved"


def run(folder, check):
    r.frozen()
    model = net.Retrieval(folder)
    with local_imports():
        sys.path.insert(0, str(net.CATALOGUE.parent))
        import catalogue
    if catalogue.__file__ != str(net.CATALOGUE):
        raise ValueError("Wrong metadata parser")
    labels = model.drugs
    raw = catalogue.read("compoundinfo_beta.txt")
    lib = catalogue.library()
    if not lib.pert_id.is_unique:
        raise ValueError("Ambiguous ID")
    drugs = r.read(P / "matches.csv").query("panel=='lab'")
    measured = read(r.LABDIR / "outcomes.csv").set_index("id", verify_integrity=True)
    rows = []
    # Exact parent, deposited key, and same connectivity are different claims.
    by_prefix = {k: g for k, g in raw.groupby(raw.inchi_key.str[:14])}
    by_parent = {k: g for k, g in lib.groupby("key")}
    for q in drugs.itertuples():
        u = measured.loc[q.id]
        if u.key != q.key or u["name"] != q.name:
            raise ValueError("Different parent")
        related = by_prefix.get(q.key[:14], raw.iloc[:0])
        exact = by_parent.get(q.key, lib.iloc[:0])
        status = reason(q.key, labels, related, exact, related)
        if q.matched != (status == "Mapped"):
            raise ValueError("Mismatch with prediction universe")

        def join(a):
            return "|".join(sorted(set(a)))

        rows.append(
            {
                "name": q.name,
                "key": q.key,
                "outcome": u.outcome,
                "flag": u.flag,
                "near": u.near,
                "strict": u.strict,
                "status": status,
                "ids": join(exact.pert_id),
                "deposited": join(related.loc[related.inchi_key.eq(q.key), "pert_id"]),
                "related": join(related.pert_id),
                "related_outputs": join(
                    related.loc[related.pert_id.isin(labels), "pert_id"]
                ),
            }
        )
    data = pd.DataFrame(rows)
    by = data.groupby("status", as_index=False).agg(
        drugs=("key", "size"),
        hits=("outcome", lambda v: v.eq("pass").sum()),
        unresolved=("outcome", lambda v: v.eq("unknown").sum()),
        flags=("flag", "sum"),
        other_RNA=("near", "sum"),
    )
    files = [r.LOCK, HERE / "inverse_coverage.py", r.LABDIR / "outcomes.csv"]
    for name, output in [("coverage.csv", data), ("causes.csv", by)]:
        dest = P / name
        emit(dest, output, check)
        files.append(dest)
    emit(
        P / "coverage.json",
        {
            "metadata": catalogue.PINS["compoundinfo_beta.txt"],
            "hashes": {str(f.relative_to(ROOT.parent)): stamp(f) for f in files},
        },
        check,
    )
    print(D, by.to_string(index=False))


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.weights, a.check)
