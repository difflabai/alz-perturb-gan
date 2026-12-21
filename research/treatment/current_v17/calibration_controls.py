"""Check every control split in the original two-level neuronal assay."""

import argparse
import itertools

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import calibration_fit as fit
    from calibration_core import HERE, ROOT, P, emit, read, stamp
with local_imports():
    import treated_levels as lab
require_local(lab, lab.p, fit)
PLAN = "e73e87366ebf2de109c35452ebcf5c15f62a840d"
DRUG = "LUKBXSAWLPMMSZ-OWOJBTEDSA-N"
METHODS = lab.p.SOURCES
INFILES = [
    HERE / "CALIBRATION_CONTROLS.md",
    HERE / "treated/neural_doses.csv",
    HERE / "treated/neural_pairs.csv",
    ROOT / "neural/coverage.csv",
    fit.LOCK,
    HERE / "treated_levels.py",
    HERE / "treated_score.py",
    HERE / "calibration_controls.py",
]
OUTFILES = [
    P / f
    for f in ["controls.csv", "control_groups.csv", "control_noise.csv", "wells.csv"]
]


def split(n):
    if n < 7:
        raise ValueError("Too few controls")
    shifts = np.array(list(itertools.combinations(range(n), n // 2)))
    mask = np.zeros((len(shifts), n), bool)
    mask[np.arange(len(shifts))[:, None], shifts] = True
    return shifts, np.nonzero(~mask)[1].reshape(len(shifts), -1)


def placebo(state, n):
    # With one shared solvent reference, the minimum across all six
    # treatment wells is invariant to their assignment to low and high.
    # Each 6-subset represents 20 ordered pairs of three.
    selected = np.array(list(itertools.combinations(range(n), 6)))
    masks = np.ones((len(selected), n), bool)
    masks[np.arange(len(selected))[:, None], selected] = False
    if n <= 6:
        raise ValueError("No controls left")
    arr = np.eye(n)
    z = arr[selected] - (masks / (n - 6))[:, None, :]
    x = lab.score(state, z.reshape(-1, n))
    out = x.reshape(len(selected), 6, -1).min(1)
    if not np.isfinite(out).all():
        raise ValueError("Unscored solvent")
    return out


def compare(state, na, nb, n):
    m = na + nb + n
    eye = np.eye(m)
    c = eye[na + nb :]
    first, second = split(n)
    omission = np.nonzero(~np.eye(n, dtype=bool))[1].reshape(n, n - 1)
    data = {}
    for kind, z, q in [
        ("shared", c[None], c[None]),
        ("halves", c[first], c[second]),
        ("leave", c[omission], c[omission]),
    ]:
        pre = eye[:na][None] - z.mean(1)[:, None]
        post = eye[na : na + nb][None] - q.mean(1)[:, None]
        a, b = [
            lab.score(state, t.reshape(-1, m)).reshape(len(z), -1, len(METHODS))
            for t in [pre, post]
        ]
        low, high = [lab.score(state, t.mean(1)) for t in (pre, post)]
        data[kind] = {
            "low": low,
            "high": high,
            "well_low": a.min(1),
            "well_high": b.min(1),
            "both": (low > 0) & (high > 0),
            "every": (a.min(1) > 0) & (b.min(1) > 0),
            "minimum": np.minimum(a.min(1), b.min(1)),
            "wells": np.concatenate([a, b], axis=1),
        }
    return data


def results(args):
    choices = fit.frozen()[0]
    roster = set(zip(choices.block, choices.key, strict=True))
    kept, mat, axes, groups = lab.load(args.counts, args.dictionary)
    archive = read(INFILES[1])
    archive = archive[archive.comparison.eq("common")].set_index(
        ["plate", "drug", "panel", "method", "controls"], verify_integrity=True
    )
    jobs = [
        (h, a)
        for h, a in lab.register(kept)
        if h["comparison"] == "common" and h["eligible"]
    ]
    entries = []
    wells = []
    noises = []
    for plate in sorted(kept.plate.unique()):
        c = kept.index[kept.plate.eq(plate) & kept.drug.eq("dmso")].sort_values()
        n = len(c)
        for name, mask in groups.items():
            x = mat.to_numpy()[:, mask]
            d = axes[mask]
            null = placebo(lab.make(x[kept.index.get_indexer(c)], d), n)
            for j, method in enumerate(METHODS):
                noises.append(
                    {
                        "plate": plate,
                        "panel": name,
                        "method": method,
                        "solvents": n,
                        "reference": n - 6,
                        "subsets": len(null),
                        "allocations": len(null) * 20,
                        "positive": int((null[:, j] > 0).sum()) * 20,
                        "rate": (null[:, j] > 0).mean(),
                        "p95": np.quantile(null[:, j], 0.95),
                        "maximum": np.max(null[:, j]),
                    }
                )
            for h, (i1, i2) in jobs:
                if h["plate"] != plate:
                    continue
                key = h["inchikey"]
                metadata = {
                    "plate": plate,
                    "drug": h["drug"],
                    "inchikey": key,
                    "in_test": (plate, key) in roster,
                    "n_low": len(i1),
                    "n_high": len(i2),
                    "panel": name,
                    "genes": int(mask.sum()),
                }
                ix = i1.append([i2, c])
                if not ix.is_unique or not ix.isin(kept.index).all():
                    raise ValueError("Changed well identities")
                state = lab.make(x[kept.index.get_indexer(ix)], d)
                data = compare(state, len(i1), len(i2), n)
                for j, method in enumerate(METHODS):
                    for which, label in (("shared", "shared"), ("halves", "split")):
                        rec = archive.loc[(plate, h["drug"], name, method, label)]
                        for k in [
                            "low",
                            "high",
                            "well_low",
                            "well_high",
                            "every",
                            "both",
                        ]:
                            np.testing.assert_allclose(
                                rec[k], data[which][k][0, j], atol=1e-11, rtol=0
                            )
                    shared = data["shared"]
                    minimum = shared["minimum"][0, j]
                    lo = data["halves"]["minimum"][:, j]
                    out = data["leave"]["minimum"][:, j]
                    fits = len(i1) == len(i2) == 3
                    noise = int(np.sum(null[:, j] >= minimum - 1e-12))
                    entries.append(
                        dict(
                            **metadata,
                            method=method,
                            solvents=n,
                            low=shared["low"][0, j],
                            high=shared["high"][0, j],
                            minimum=minimum,
                            shared_both=shared["both"][0, j],
                            shared_every=shared["every"][0, j],
                            original_split=lo[0] > 0,
                            allocations=len(lo),
                            both=int(data["halves"]["both"][:, j].sum()),
                            every=int((lo > 0).sum()),
                            fraction=(lo > 0).mean(),
                            worst=lo.min(),
                            best=lo.max(),
                            leave_out=len(out),
                            leave_positive=int((out > 0).sum()),
                            leave_min=out.min(),
                            all_controls=minimum > 0 and lo.min() > 0 and out.min() > 0,
                            solvent_at_least=20 * noise if fits else np.nan,
                            solvent_total=len(null) * 20 if fits else np.nan,
                            solvent_fraction=noise / len(null) if fits else np.nan,
                        )
                    )
                    for pos, well in enumerate(i1.append(i2)):
                        r = kept.loc[well]
                        checks = data["halves"]["wells"][:, pos, j]
                        wells.append(
                            dict(
                                **metadata,
                                method=method,
                                well=well,
                                gsm=r.gsm,
                                um=r.level_uM,
                                total=r.total,
                                score=shared["wells"][0, pos, j],
                                first_split=checks[0],
                                lowest=checks.min(),
                                highest=checks.max(),
                                positive=int((checks > 0).sum()),
                                assignments=len(checks),
                            )
                        )
    out = pd.DataFrame(entries)
    ref = out[out.in_test]
    if (
        len(out) != len(jobs) * 9
        or len(ref) != 57 * 9
        or len(ref[ref.inchikey.eq(DRUG)]) != 9
    ):
        raise ValueError("Changed comparison pool")
    summary = out.groupby(["in_test", "plate", "panel", "method"], as_index=False).agg(
        drugs=("drug", "size"),
        shared_both=("shared_both", "sum"),
        shared_every=("shared_every", "sum"),
        original_split=("original_split", "sum"),
        both_original=(
            "minimum",
            lambda v: ((v > 0) & out.loc[v.index, "original_split"]).sum(),
        ),
        all_controls=("all_controls", "sum"),
    )
    return out, summary, pd.DataFrame(noises), pd.DataFrame(wells)


def run(args):
    tables = results(args)
    for file, z in zip(OUTFILES, tables, strict=True):
        emit(file, z, args.check)
    meta = {str(f.relative_to(ROOT)): stamp(f) for f in INFILES + OUTFILES}
    emit(P / "control_checks.json", {"files": meta, "plan": PLAN}, args.check)
    r = tables[0]
    print(
        r[r.inchikey.eq(DRUG)][
            [
                "method",
                "panel",
                "minimum",
                "every",
                "allocations",
                "worst",
                "leave_positive",
                "solvent_fraction",
            ]
        ].to_string(index=False)
    )
    print(
        r[r.in_test & r.all_controls & r.panel.eq("all")][
            ["drug", "method", "fraction"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    fit.source.arguments(p)
    p.add_argument("--check", action="store_true")
    run(p.parse_args())
