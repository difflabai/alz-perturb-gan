"""Join archived experiments by chemical identity and separate all linked families."""

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

import warning_fit as fit
from warning_fit import m, s

ROOT = s.HERE / "amyloid_cross"
RAW = s.ROOT.parents[1] / "paper_watch/drug_screen"
ARCH = RAW / "amyloid"
MAP = RAW / "amyloid_model"
ROUND = s.ROOT.parent / "rounds/2026-12-20-amyloid"
PLAN = "4e954be881aa0b949d285a4bc5708217157b7901"
IDENTITIES = ["source_row", "screen_name", "parent"]
GATES = ["ab42", "ratio", "survival"]
ATP = "worst_viability"
TAU = "worst_tau"
FEATURES = [
    *m.FEATURES[:2],
    "Image regression",
    "RNA regression",
    "Count at 3.33",
    "Count at 10",
    "Tau",
    "ATP",
    *m.FEATURES[8:],
]


def key(p):
    if not p:
        return ""
    mol = Chem.MolFromSmiles(p)
    if mol is None:
        raise ValueError("Invalid structure")
    k = Chem.MolToInchiKey(mol)
    if not k or len(k) != 27:
        raise ValueError("No chemical key")
    return k


def identity():
    d = pd.read_csv(
        ARCH / "primary.csv",
        usecols=["source_row", "screen_name", "vehicle"],
        keep_default_na=False,
    )
    if len(d) != 1280 or d.vehicle.sum() != 22:
        raise ValueError("Primary experiment")
    rows = pd.read_csv(
        ARCH / "sample_results.csv", usecols=IDENTITIES, keep_default_na=False
    )
    patch = pd.read_csv(
        MAP / "revised_assay_identities.csv",
        usecols=[*IDENTITIES, "decision"],
        keep_default_na=False,
    )
    orig = rows.set_index("source_row", verify_integrity=True)
    u = patch.set_index("source_row", verify_integrity=True)
    eligible = d[~d.vehicle].set_index("source_row").screen_name
    if not eligible.equals(orig.screen_name) or not orig.loc[
        u.index
    ].screen_name.equals(u.screen_name):
        raise ValueError("Changed source order")
    if orig.parent[orig.parent.ne("")].nunique() != 1168:
        raise ValueError("Original roster")
    a = orig.rename(columns={"parent": "original"}).copy()
    p = orig.parent.copy()
    p.loc[u.index] = u.parent
    a["parent"] = p
    a["key"] = p.map(key)
    a["reason"] = "unchanged"
    a.loc[u.index, "reason"] = u.decision
    if a[a.key != ""].key.nunique() != 1186:
        raise ValueError("Revised parent count")
    return a.reset_index()


def families(t):
    # Closure is computed over the entire 1,516-drug panel before reducing to the overlap.
    te = rdMolStandardize.TautomerEnumerator()
    triples = []
    for v in t.itertuples():
        taut = Chem.MolToSmiles(
            te.Canonicalize(Chem.MolFromSmiles(v.parent)), isomericSmiles=False
        )
        triples.append((v.family, v.key[:14], taut))
    src = []
    dest = []
    for j in range(3):
        first = {}
        for i, group in enumerate(triples):
            src.append(i)
            dest.append(first.setdefault(group[j], i))
    g = connected_components(
        csr_matrix((np.ones(len(src)), (src, dest)), shape=(len(t), len(t))),
        directed=False,
    )[1]
    part = t.assign(group=g).groupby("group")
    frame = t[["key"]].copy()
    frame["family"] = part.family.transform("min")
    frame["order"] = part.order.transform("min")
    if not frame.family.groupby(t.family).nunique().eq(1).all():
        raise ValueError("Family split")
    return frame


def assign(t):
    size = t.groupby(["family", "order"]).size().reset_index(name="size")
    if not size.family.is_unique or not size.order.is_unique:
        raise ValueError("Group order")
    load = np.zeros(s.SPLITS, int)
    folds = {}
    for r in size.sort_values(["size", "order"], ascending=[False, True]).itertuples():
        k = int(load.argmin())
        load[k] += r.size
        folds[r.family] = k
    part = t.family.map(folds).to_numpy()
    if min(load) < m.N or t.groupby(part).family.nunique().min() < 2:
        raise ValueError("Sparse folds")
    return part


def roster():
    old = s.frozen()
    records = identity()
    source = pd.read_csv(
        RAW / "results/held_out_predictions.csv",
        usecols=["parent", "name", "cas"],
        keep_default_na=False,
    )
    source["key"] = source.parent.map(key)
    old = old[["key", "family", "order", "um", "name", "listed"]].merge(
        source[["key", "parent", "cas"]], on="key", validate="one_to_one"
    )
    if (
        len(old) != 1516
        or not old.um.eq(5).all()
        or not old.key.is_monotonic_increasing
    ):
        raise ValueError("Tau screen")
    fam = families(old)
    t = old.drop(columns=["family", "order"]).merge(
        fam, on="key", validate="one_to_one"
    )
    a = (
        records[records.key.ne("")]
        .groupby("key")
        .agg(
            primary=("screen_name", lambda z: " | ".join(sorted(set(z)))),
            rows=("parent", "size"),
            unchanged=("reason", lambda x: x.eq("unchanged").all()),
            matched=("parent", "min"),
        )
    )
    t = (
        t.join(a, on="key", how="inner", validate="one_to_one")
        .sort_values("key")
        .reset_index(drop=True)
    )
    n = s.table(s.WIDE / "outcomes.csv").set_index("key", verify_integrity=True)
    t["tau_rows"] = t.key.map(n.source_rows)
    t["strict"] = t.rows.eq(1) & t.tau_rows.eq(1) & t.unchanged & t.matched.eq(t.parent)
    t["fold"] = assign(t)
    if not t.key.is_unique or t.isna().any().any():
        raise ValueError("Invalid assay join")
    records["paired"] = records.key.isin(t.key)
    return t, records


def receipt():
    files = [
        ARCH / f
        for f in (
            "sample_results.csv",
            "primary.csv",
            "retest.csv",
            "parent_results.csv",
        )
    ]
    files.extend(
        [
            MAP / "revised_assay_identities.csv",
            RAW / "results/held_out_predictions.csv",
            s.HERE / "AMYLOID_PLAN.md",
            s.HERE / "amyloid_data.py",
            s.HERE / "warning_fit.py",
            s.HERE / "warning_model.py",
            s.OUT / "inputs.json",
            s.OUT / "lock.json",
            s.WIDE / "outcomes.csv",
            s.WIDE / "groups.csv",
        ]
    )
    return {
        "plan": PLAN,
        "version": fit.pg.RELEASE,
        "wheel": fit.pg.WHEEL,
        "rdkit": rdBase.rdkitVersion,
        "files": {str(f.relative_to(s.ROOT.parents[1])): s.stamp(f) for f in files},
        "proposal": s.stamp(s.LUNG / "measurement_plan/proposal_model.py"),
        "cellgemma": fit.cr.cd.REVISION,
        "features": FEATURES,
    }


def inputs():
    ptr = json.loads((ROOT / "inputs.json").read_text())
    if ptr["sources"] != receipt() or any(
        v != s.stamp(ROOT / f) for f, v in ptr["joined"].items()
    ):
        raise ValueError("Frozen data changed")
    return s.table(ROOT / "roster.csv")


def backgrounds(t):
    z = (
        s.table(s.WIDE / "outcomes.csv")
        .set_index("key", verify_integrity=True)
        .loc[t.key]
    )
    frozen = pd.read_csv(
        RAW / "results/held_out_predictions.csv",
        usecols=["parent", ATP, TAU, "network"],
        keep_default_na=False,
        float_precision="round_trip",
    )
    p = frozen.set_index("parent", verify_integrity=True).loc[t.parent]
    for name in (ATP, TAU):
        np.testing.assert_allclose(z[name], p[name], rtol=0, atol=1e-10)
    v = z[[TAU, ATP]].reset_index(drop=True)
    v["network"] = p.network.to_numpy(float)
    v["margin"] = np.minimum(-2 - v[TAU], 1 + v[ATP])
    if not np.isfinite(v.to_numpy(float)).all():
        raise ValueError("External inputs")
    return v


def study(t):
    x, _ = fit.frozen()
    f = fit.study(x)
    i = pd.Index(x.key).get_indexer(t.key)
    if min(i) < 0 or len(i) != len(set(i)):
        raise ValueError("Roster mismatch")
    v = backgrounds(t)
    h = f.static[i].copy()
    h[:, [4, 5]] = -h[:, [6, 7]]
    h[:, 6] = -v[TAU]
    h[:, 7] = v[ATP]
    mapping = {1: 1, 2: 4, 3: 5, 9: 9, 11: 11, 13: 13, 15: 15}
    kernels = {k: f.kernels[j][np.ix_(i, i)] for k, j in mapping.items()}
    obj = Linked(
        t.family.to_numpy(),
        t.fold.to_numpy(int),
        t.order.to_numpy(int),
        h,
        kernels,
        f.observed[i],
    )
    obj.validate()
    return obj, v


class Linked(m.Study):
    def validate(self):
        # Check the original Study contract with image and RNA locations restored.
        if (
            set(self.kernels) != {1, 2, 3, 9, 11, 13, 15}
            or not np.isfinite(self.static[:, 6:8]).all()
        ):
            raise ValueError("Linked inputs")
        if not np.array_equal(
            np.isfinite(self.static[:, 4:6]), self.observed[:, 2:].astype(bool)
        ):
            raise ValueError("Count coverage changed")
        for j in (2, 3):
            if not np.array_equal(
                self.observed[:, j - 2], np.diag(self.kernels[j]) > 0
            ):
                raise ValueError("Data coverage changed")
        restored = {
            4 if k == 2 else 5 if k == 3 else k: v for k, v in self.kernels.items()
        }
        m.Study(
            self.family, self.group, self.order, self.static, restored, self.observed
        ).validate()


def gate(z):
    return (z.ab42 <= 0.8) & (z.ratio <= 1) & (z.survival >= 0.9)


def data(keys):
    """Fetch only requested primary outcomes. Lower-concentration results are isolated."""
    v = s.table(ROOT / "mapping.csv")
    a = v[v.key.isin(keys)][["key", "source_row", "screen_name"]]
    x = pd.read_csv(
        ARCH / "primary.csv",
        usecols=["source_row", "screen_name", *GATES],
        float_precision="round_trip",
        keep_default_na=False,
    )
    u = a.merge(x, on=["source_row", "screen_name"], validate="one_to_one")
    if len(u) != len(a) or not np.isfinite(u[GATES].to_numpy(float)).all():
        raise ValueError("Missing outcomes")
    grouped = u.groupby("key").agg(
        ab42=("ab42", "max"), ratio=("ratio", "max"), survival=("survival", "min")
    )
    v = grouped.loc[list(keys)].reset_index()
    if not v.key.is_unique or list(v.key) != list(keys):
        raise ValueError("Outcome mismatch")
    v["joint"] = gate(v)
    return v


def run(check):
    t, z = roster()
    sizes = t.groupby("fold").agg(
        parents=("key", "size"),
        families=("family", "nunique"),
        strict=("strict", "sum"),
        listed=("listed", "sum"),
    )
    files = {"roster.csv": t, "mapping.csv": z, "splits.csv": sizes.reset_index()}
    for f, v in files.items():
        s.save(ROOT / f, v, check)
    s.save(
        ROOT / "inputs.json",
        {"sources": receipt(), "joined": {f: s.stamp(ROOT / f) for f in files}},
        check,
    )
    x, v = study(inputs())
    print(
        len(t),
        "matched",
        t.strict.sum(),
        "strict",
        t.family.nunique(),
        "families",
        sizes.parents.to_list(),
        x.observed.sum(0).astype(int),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
