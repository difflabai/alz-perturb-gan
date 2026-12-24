"""Select two levels by exposure only and run the same translation in tissue models."""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

import screen as s
from populations import Clouds, populations
from simulate import SCALES, order

ROOT = s.HERE / "levels"
MATRIX = "5597abf71005158931beb9d89af0f37f2bc31a7e05fa869ca77df17d351b474d"
FEATURES = "e739d06bad42ff9285c00b778e65d8999425062a3375cc7e7cdab0e7154490b5"
LIBRARY, N, LINE = {
    "alz": (193, 10, "NPC"),
    "copd": (529, 170, "A549"),
    "osteo": (329, 161, "THP1"),
}[s.STUDY]
BUDGET = 3
RANKERS = ("particles", "mean", "projection", "reverse")
META = {
    "extended/enrolled.csv": ["key", "name", "inchikey", "group"],
    "parent_levels/current.csv": ["key", "free_peak_min_uM", "free_peak_max_uM"],
    "available_peaks/adjustments.csv": ["key", "set_aside"],
    "active_forms/medicines.csv": ["key", "main_hold", "lower_hold"],
}


def pair(vals, limit):
    doses = np.unique(np.asarray(vals, float))
    if (doses <= 0).any() or not np.isfinite(doses).all():
        raise ValueError("Invalid exposure")
    valid = doses[doses <= limit]
    if len(valid) == 0:
        return np.nan, np.nan
    second = valid[valid <= valid[-1] / 2]
    return valid[-1], second[-1] if len(second) else np.nan


def library():
    if (
        json.loads((s.BASE / "repurpose/freeze.json").read_text())["target_line"]
        != LINE
    ):
        raise ValueError("Different drug-response cells")
    inventory = [
        s.read(s.BASE / f, usecols=cols).set_index("key", verify_integrity=True)
        for f, cols in META.items()
    ]
    t = inventory[0].query("group in ['original','added']").sort_index().copy()
    for df in inventory[1:]:
        t = t.join(df.loc[t.index], validate="one_to_one")
    if len(t) != LIBRARY or not t.inchikey.is_unique:
        raise ValueError("Missing or repeated drug")
    listed = set()
    for src in ("repurpose", "extended"):
        listed.update(s.read(s.BASE / src / "products.csv", usecols=["key"]).key)
    if set(t.index) - listed:
        raise ValueError("No product record")
    t["limit"] = pd.to_numeric(t.free_peak_min_uM.replace("", np.nan), errors="raise")
    cols = ["key", "inchikey", "sig_id", "pert_id", "pert_dose"]
    sig = s.read(s.BASE / "extended/signatures.csv.gz", usecols=cols)
    sig = sig.loc[sig.key.isin(t.index)].sort_values("sig_id")
    if not sig.sig_id.is_unique or not np.all(
        t.loc[sig.key, "inchikey"].to_numpy() == sig.inchikey
    ):
        raise ValueError("Incorrect drug identity")
    keep = [
        pert not in t.loc[key, "set_aside"].split("|")
        for key, pert in zip(sig.key, sig.pert_id, strict=True)
    ]
    sig = sig[keep].copy()
    levels = sig.groupby("key").pert_dose.unique().to_dict()
    t["high"], t["low"] = zip(
        *(pair(levels.get(k, []), v) for k, v in t.limit.items()), strict=True
    )
    t["role"] = np.select(
        [~t.index.isin(levels), t.limit.isna(), t.high.isna(), t.low.isna()],
        ["identity", "no peak", "above peak", "no half-level"],
        default="pair",
    )
    eligible = t[t.role.eq("pair")].sort_values("inchikey")
    if (
        len(eligible) != N
        or (eligible.low * 2 > eligible.high).any()
        or (eligible.high > eligible.limit).any()
    ):
        raise ValueError("Invalid pairs")
    selections = {}
    for side in ("high", "low"):
        v = sig[sig.pert_dose.eq(sig.key.map(eligible[side]))].sort_values(
            ["key", "sig_id"]
        )
        if set(v.key) != set(eligible.index):
            raise ValueError("Missing concentration")
        selections[side] = v
    if set(selections["high"].sig_id) & set(selections["low"].sig_id):
        raise ValueError("Reused signatures")
    return t, eligible, selections


def read_responses(lincs, choices, panel, fast=False):
    import h5py

    f = lincs / "cp_coeff_mat.gctx"
    genes = lincs / "geneinfo_beta.txt"
    if (
        (not fast and s.sha(f) != MATRIX)
        or f.stat().st_size != 36084518760
        or s.sha(genes) != FEATURES
    ):
        raise ValueError("Changed upstream archive")
    names = s.read(genes, sep="\t")
    landmarks = set(names.loc[names.feature_space.eq("landmark"), "gene_symbol"])
    with h5py.File(f, "r") as h:
        cols = pd.Index(h["0/META/ROW/id"][:].astype(str).ravel())
        ids = pd.Index(h["0/META/COL/id"][:].astype(str).ravel())
        loc = ids.get_indexer(choices.sig_id)
        keep = cols.isin(landmarks)
        if (
            not ids.is_unique
            or not cols.is_unique
            or keep.sum() != 978
            or (loc < 0).any()
        ):
            raise ValueError("Unmatched signature or gene")
        matrix = h["0/DATA/0/matrix"]
        if matrix.shape != (len(ids), len(cols)):
            raise ValueError("Matrix order")
        # Accumulate only the requested level. No other responses enter a score.
        values = np.empty((len(loc), 978))
        block = matrix.chunks[0] if matrix.chunks else 1024
        for index in np.unique(loc // block):
            which = np.flatnonzero(loc // block == index)
            order_idx = which[np.argsort(loc[which])]
            values[order_idx] = matrix[loc[order_idx], :][:, keep]
    unit = pd.DataFrame(s.unit(values), index=choices.key, columns=cols[keep])
    reps = unit.groupby(level=0).mean().loc[panel.index]
    if not np.isfinite(reps).all().all():
        raise ValueError("Unresolved measurement")
    return pd.DataFrame(
        s.unit(reps.to_numpy()), index=panel.index, columns=reps.columns
    )


def breakdown(source, genes):
    """Reconstruct the precursor and day-nine profiles with explicit labels."""
    import torch
    from particlegan import get_recipe

    sys.path.insert(0, str(s.V17))
    import context_data as c
    import label_lock as ll
    import reconstruction_data as rd
    from v17 import Conditional

    if (
        not __debug__
        or version("particlegan") != "0.20.0"
        or get_recipe(s.RECIPE).name != "unified_v17"
    ):
        raise ValueError("Inference settings")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    record = json.loads((s.V17 / "labels/lock.json").read_text())["hashes"]
    for sp, x, z, training, rows in rd.setups(source):
        w = c.donor_weights(sp)
        c.audit(w, sp)
        np.testing.assert_array_equal(training[rows], np.isin(sp.donor, sp.train))
        np.testing.assert_allclose(z[rows], sp.coord, atol=1e-5, rtol=1e-5)
        keep = genes.intersection(x.columns, sort=False)
        if len(keep) != 975:
            raise ValueError("Wrong gene overlap")
        data = x[keep].to_numpy(float)
        beta = c.coefficient(z[training], data[training])
        # Reverse the order in the formation helper. Here we seek day 9 to day 0.
        direct = Clouds.weighted(data[rows], w[::-1])
        projected = Clouds.weighted(sp.coord.astype(float) @ beta, w[::-1])
        particles, files = {}, {}
        for seed in s.SEEDS:
            arm = "v17-mixed"
            path = ll.file(arm, sp.name, seed)
            digest = s.sha(path)
            if record[str(path.relative_to(s.V17))] != digest:
                raise ValueError("Model hash mismatch")
            with np.load(path, allow_pickle=False) as t:
                if (
                    ll.verify(t, arm, sp.name, seed) != "completed"
                    or t["training_sha256"].item() != sp.signature()
                ):
                    raise ValueError("Failed training or mismatched donors")
                model = Conditional(16, 8).eval()
                model.net.load_state_dict(
                    {k: torch.from_numpy(t["net." + k]) for k in model.net.state_dict()}
                )
                centers = torch.from_numpy(t["centers"])
                with torch.inference_mode():
                    points = np.stack(
                        [
                            model(
                                centers, torch.full((64,), k, dtype=torch.long)
                            ).numpy()
                            for k in (0, 1)
                        ]
                    )
                np.testing.assert_array_equal(points, t["support_3000"])
                particles[seed] = Clouds.uniform(points[::-1].astype(float) @ beta)
                files[seed] = digest
        counts = [len(np.unique(sp.donor[row > 0])) for row in w]
        yield sp.name, keep, direct, projected, particles, files, counts


def infer(data, source, cache):
    setups = (
        breakdown(source, data.columns)
        if s.BONE
        else populations(data.columns, source, cache)
    )
    records, receipts = [], []
    for fold, genes, raw, proj, models, files, counts in setups:
        step = raw.gap()
        inputs = s.unit(data[genes].to_numpy())
        for seed in s.SEEDS:
            d, v = models[seed].gains(inputs, [step * x for x in SCALES])
            np.testing.assert_allclose(v[-1], 0, atol=1e-9)
            receipts.append(
                {
                    "fold": fold,
                    "seed": seed,
                    "genes": len(genes),
                    "group0": counts[0],
                    "group1": counts[1],
                    "step": step * s.ALPHA,
                    "distance": d,
                    "sha256": files[seed],
                }
            )
            scores = {
                "key": data.index,
                "fold": fold,
                "seed": seed,
                "particles": v[0],
                "small": v[1],
                "large": v[2],
                "reverse": v[3],
                "mean": raw.means().gains(inputs, [step * s.ALPHA])[1][0],
                "projection": proj.gains(inputs, [step * s.ALPHA])[1][0],
            }
            records.append(pd.DataFrame(scores))
    if len(receipts) != 6:
        raise ValueError("Incomplete tissue simulation")
    return (
        pd.concat(records, ignore_index=True).round(11),
        pd.DataFrame(receipts),
        pd.DataFrame({"gene": genes}),
    )


def rank(panel, phase, check=False):
    path = ROOT / phase
    runs = s.read(path / "runs.csv.gz")
    t = panel[
        ["name", "inchikey", "limit", "high", "low", "main_hold", "lower_hold"]
    ].copy()
    if (
        runs.duplicated(["key", "fold", "seed"]).any()
        or len(runs) != N * 6
        or set(runs.key) != set(panel.index)
        or not (runs.groupby("key").size() == 6).all()
    ):
        raise ValueError("Wrong fits")
    columns = [*RANKERS, "small", "large"]
    gains = runs.groupby("key")[columns].mean().loc[t.index].round(9)
    t = t.join(gains)
    t["positive_fits"] = runs.particles.gt(0).groupby(runs.key).sum()
    for col in columns:
        a = t.set_index("inchikey")[col]
        t[col + "_rank"] = t.inchikey.map(order(a))
    s.save(path / "ranks.csv", t.sort_values("particles_rank").reset_index(), check)
    if phase == "high":
        s.save(
            path / "picks.json",
            {
                s.METHODS[k]: t.nsmallest(BUDGET, k + "_rank").inchikey.tolist()
                for k in RANKERS
            },
            check,
        )
    return t


def digest(phase, profile):
    files = [
        s.HERE / name
        for name in (
            "levels.py",
            "screen.py",
            "populations.py",
            "simulate.py",
            "LEVEL_PLAN.md",
        )
    ]
    files += [
        s.BASE / p
        for p in (
            *META,
            "extended/signatures.csv.gz",
            "repurpose/freeze.json",
            "extended/products.csv",
            "repurpose/products.csv",
        )
    ]
    dest = ROOT / phase
    paths = ["ranks.csv", "runs.csv.gz", "models.csv", "genes.csv", "signatures.csv"]
    if phase == "high":
        paths += ["picks.json", "inventory.csv"]
    return {
        "line": LINE,
        "study": s.STUDY,
        "profile": profile,
        "matrix": MATRIX,
        "geneinfo": FEATURES,
        "inputs": {str(p.relative_to(s.BASE)): s.sha(p) for p in files},
        "outputs": {k: s.sha(dest / k) for k in paths},
    }


def verify(phase):
    receipt = json.loads((ROOT / phase / "lock.json").read_text())
    if digest(phase, receipt["profile"]) != receipt:
        raise ValueError("Changed paired-level release")
    return receipt["profile"]


def execute(args):
    inv, panel, choices = library()
    phase = args.phase
    if phase == "low" or args.aggregate:
        verify("high")
    path = ROOT / phase
    check = args.check or args.aggregate
    if phase == "high":
        s.save(path / "inventory.csv", inv.reset_index(), check)
    s.save(path / "signatures.csv", choices[phase], check)
    if args.aggregate:
        profile = verify(phase)
    else:
        if not args.source or not args.cache or not args.lincs:
            raise ValueError("Provide source, cache and LINCS directories")
        result = read_responses(
            args.lincs, choices[phase], panel, args.verified_archive
        )
        profile = s.signature(result)
        runs, models, genes = infer(result, args.source, args.cache)
        for label, df in (
            ("runs.csv.gz", runs),
            ("models.csv", models),
            ("genes.csv", genes),
        ):
            s.save(path / label, df, check)
    ranked = rank(panel, phase, check)
    s.save(path / "lock.json", digest(phase, profile), check)
    print(phase, LINE, len(ranked), int((ranked.particles > 0).sum()))
    print(
        ranked.nsmallest(3, "particles_rank")[
            ["name", "high", "low", "particles", "mean_rank", "positive_fits"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("high", "low"))
    for arg in ("lincs", "source", "cache"):
        ap.add_argument("--" + arg, type=Path)
    ap.add_argument(
        "--verified-archive",
        action="store_true",
        help="Skip a redundant hash of the already verified 36 GB file",
    )
    ap.add_argument(
        "--aggregate",
        action="store_true",
        help="Check ranks and choices directly from the released per-fit results",
    )
    ap.add_argument("--check", action="store_true")
    execute(ap.parse_args())
