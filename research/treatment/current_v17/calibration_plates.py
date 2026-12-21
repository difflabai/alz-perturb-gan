"""Use the same drug on both neural plates as an imperfect batch check."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import calibration_controls as check
    from calibration_controls import HERE, METHODS, ROOT, P, emit, fit, lab, read, stamp
    from calibration_core import unit
require_local(check, fit, lab)
PLAN = "2f773e2bf482c36992cb655f68d667ba15955393"
PLATES = ["DGE1", "DGE2"]
CANDIDATES = ["enzastaurin", "dactolisib", "neratinib", "y-27632", "resveratrol"]
CODE = ["plate", "drug", "level_uM"]
MARKS = ROOT / "neural/reagents.csv"
FILES = [
    P / f
    for f in ["bridges.csv", "crossovers.csv", "shifts.csv.gz", "shift_summary.csv"]
]


def anchors(meta):
    standard = read(MARKS)
    a = standard.pivot(
        index=["drug", "id", "inchikey"], columns="plate", values="identity"
    )
    a = a.dropna().reset_index()
    compounds = a[a.inchikey.ne("")][["drug", "id", "inchikey"]]
    if len(compounds) != 5 or not compounds.drug.is_unique:
        raise ValueError("Changed bridge identities")
    available = []
    for _, r in compounds.iterrows():
        for level in (1, 10):
            marks = {}
            for pl in PLATES:
                chosen = meta[
                    meta.drug.eq(r.drug) & meta.level_uM.eq(level) & meta.plate.eq(pl)
                ]
                if not chosen.id.eq(r.id).all():
                    raise ValueError("Alternate material")
                marks[pl] = len(chosen)
            available.append(
                dict(r, um=level, **marks, eligible=min(marks.values()) >= 3)
            )
    return pd.DataFrame(available)


def estimate(shifts, exclude):
    x = [a for k, a in shifts.items() if k not in exclude]
    if len(x) < 2:
        raise ValueError("No remaining comparison")
    return np.mean(x, 0)


def measurements(meta, x):
    # Keep drug means, solvent means and individual responses distinct.
    controls = {
        k: x[np.flatnonzero(meta.plate.eq(k) & meta.drug.eq("dmso"))].mean(0)
        for k in PLATES
    }
    drugs = {}
    for key, q in meta.reset_index().groupby(CODE):
        i = q.index.to_numpy()
        if not np.array_equal(meta.index[i], q.well):
            raise ValueError("Changed plate order")
        drugs[key] = x[i]
    return controls, drugs


def matched(a, controls, drugs, axis, panel):
    refs = {1: {}, 10: {}}
    out = []
    pl1, pl2 = PLATES
    for r in a[a.eligible].itertuples():
        v = [drugs[p, r.drug, r.um].mean(0) for p in PLATES]
        y = np.stack([v[i] - controls[p] for i, p in enumerate(PLATES)])
        diff = y[1] - y[0]
        refs[r.um][r.drug] = diff
        ratio = unit(y, True) @ axis
        raw = (v[1] - v[0]) @ axis
        base = (controls[pl2] - controls[pl1]) @ axis
        change = diff @ axis
        np.testing.assert_allclose(raw - base, change, rtol=0, atol=1e-10)
        for j, method in enumerate(METHODS):
            out.append(
                {
                    "drug": r.drug,
                    "um": r.um,
                    "panel": panel,
                    "method": method,
                    "plate1": ratio[0, j],
                    "plate2": ratio[1, j],
                    "difference": ratio[1, j] - ratio[0, j],
                    "raw": raw[j],
                    "vehicle": base[j],
                    "change": change[j],
                }
            )
    if set(map(len, refs.values())) != {3, 5}:
        raise ValueError("Lost bridge drug")
    for row in out:
        actual = refs[row["um"]][row["drug"]]
        j = METHODS.index(row["method"])
        row["squared_error"] = (actual**2).mean()
        row["projection_error"] = abs(row["change"])
        for amount, table in refs.items():
            name = "low" if amount == 1 else "high"
            delta = estimate(table, {row["drug"]})
            row[name + "_n"] = len(set(table) - {row["drug"]})
            row[name + "_error"] = np.square(actual - delta).mean()
            row[name + "_shift"] = delta @ axis[:, j]
            row[name + "_projection_error"] = abs(row["change"] - row[name + "_shift"])
    return refs, out


def regrade(t, drugs, controls, refs, axis, panel):
    records = []
    for r in t.drop_duplicates("id").itertuples():
        y = [drugs[r.block, r.name, v] - controls[r.block] for v in (1, 10)]
        for ref in ["original", *PLATES]:
            # Only the plate being translated needs a correction.
            sign = (
                0
                if ref == r.block or ref == "original"
                else (1 if ref == "DGE2" else -1)
            )
            shifts = [("none", "", 0, 0)] if ref == "original" else []
            if ref != "original":
                for level, m in refs.items():
                    variants = [""]
                    if r.name in CANDIDATES:
                        variants += sorted(m)
                    for dropped in variants:
                        omit = {r.name, dropped}
                        shifts.append(
                            (
                                str(level),
                                dropped,
                                len(set(m) - omit),
                                estimate(m, omit) * sign,
                            )
                        )
            for um, drop, n, d in shifts:
                a, b = [unit(v + d, True) @ axis for v in y]
                low, high = [unit(v.mean(0) + d, True) @ axis for v in y]
                for j, method in enumerate(METHODS):
                    records.append(
                        {
                            "id": r.id,
                            "drug": r.name,
                            "plate": r.block,
                            "key": r.key,
                            "panel": panel,
                            "method": method,
                            "reference": ref,
                            "from_uM": um,
                            "omitted": drop,
                            "n": n,
                            "low": low[j],
                            "high": high[j],
                            "minimum": min(a[:, j].min(), b[:, j].min()),
                            "both": low[j] > 0 and high[j] > 0,
                            "every": min(a[:, j].min(), b[:, j].min()) > 0,
                        }
                    )
    return records


def summarize(q):
    baseline = q[q.reference.eq("original")].rename(
        columns={"both": "before", "every": "all_before"}
    )
    index = ["key", "panel", "method"]
    z = q.merge(baseline[index + ["before", "all_before"]], on=index, validate="m:1")
    z = z[z.omitted.eq("")].copy()
    keys = ["plate", "panel", "method", "reference", "from_uM"]
    return (
        z.assign(
            gain=z.both & ~z.before,
            lost=z.before & ~z.both,
            all_gain=z.every & ~z.all_before,
            all_lost=z.all_before & ~z.every,
        )
        .groupby(keys, as_index=False)
        .agg(
            n=("id", "size"),
            both=("both", "sum"),
            every=("every", "sum"),
            gained=("gain", "sum"),
            lost=("lost", "sum"),
            gained_every=("all_gain", "sum"),
            lost_every=("all_lost", "sum"),
        )
    )


def run(args):
    t = fit.frozen()[0]
    kept, matrix, d, panels = lab.load(args.counts, args.dictionary)
    a = anchors(kept)
    probes = []
    out = []
    for name, mask in panels.items():
        x = matrix.to_numpy()[:, mask]
        axis = -unit(d[mask].T, True).T
        controls, drugs = measurements(kept, x)
        shifts, rows = matched(a, controls, drugs, axis, name)
        probes += rows
        out += regrade(t, drugs, controls, shifts, axis, name)
    h = pd.DataFrame(probes)
    z = pd.DataFrame(out)
    old = read(check.OUTFILES[0])
    original = z[z.reference.eq("original")].merge(
        old[old.in_test], on=["drug", "plate", "panel", "method"], validate="1:1"
    )
    if len(original) != 57 * 9:
        raise ValueError("Unequal samples")
    for k in ["low", "high", "minimum"]:
        np.testing.assert_allclose(
            original[k + "_x"], original[k + "_y"], atol=1e-11, rtol=0
        )
    summary = summarize(z)
    for f, table in zip(FILES, [a, h, z, summary], strict=True):
        emit(f, table, args.check)
    files = [
        *FILES,
        P / "control_checks.json",
        check.OUTFILES[0],
        MARKS,
        HERE / "CALIBRATION_PLATES.md",
        HERE / "calibration_plates.py",
    ]
    emit(
        P / "plate_checks.json",
        {"plan": PLAN, "files": {str(f.relative_to(ROOT)): stamp(f) for f in files}},
        args.check,
    )
    print(h[h.method.eq("direct") & h.panel.eq("all")].round(5).to_string(index=False))
    print(
        summary[summary.method.eq("direct") & summary.panel.eq("all")].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    fit.source.arguments(p)
    p.add_argument("--check", action="store_true")
    run(p.parse_args())
