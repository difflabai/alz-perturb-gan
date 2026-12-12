"""Test two separate class fits on exactly the folds and total budget used for conditioning."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from balance import fit
from diagnose import centers, empirical, measure, norm
from inputs import external, spaces
from v17 import HERE, SEEDS, SPEC_HASH, STEPS, VERSION, Conditional, configuration


def gap(p):
    return p[1] - p[0]


def replay(data, space, seed):
    assert data["training_sha256"].item() == space.signature()
    assert data["spec_sha256"].item() == SPEC_HASH and data["release"].item() == VERSION
    assert data["seed"].item() == seed
    assert data["updates"].item() == STEPS[-1] // 2
    for k in (0, 1):
        g = Conditional(16, 8)
        prefix = "arm" + str(k) + "."
        g.net.load_state_dict(
            {
                key: torch.from_numpy(data[prefix + "net." + key])
                for key in g.net.state_dict()
            }
        )
        g.select(k)
        with torch.no_grad():
            pred = g.eval()(torch.from_numpy(data[prefix + "centers"])).numpy()
        np.testing.assert_allclose(pred, data["support_3000"][k], rtol=1e-6, atol=1e-6)
    out = {n: data[f"support_{n}"].astype(float) for n in STEPS}
    assert all(a.shape == (2, 64, 8) and np.isfinite(a).all() for a in out.values())
    return out


def retrieve(folder, space, seed, train=False):
    file = folder / "independent" / f"{space.name}-{seed}.npz"
    with np.load(folder / "fit" / file.name) as previous:
        assert previous["training_sha256"].item() == space.signature()
    if train and not file.exists():
        print("Fitting", file, flush=True)
        result = fit(space, seed, "separate")
        result.update(
            training_sha256=np.array(space.signature()),
            spec_sha256=np.array(SPEC_HASH),
            release=np.array(VERSION),
            seed=np.array(seed),
            updates=np.array(STEPS[-1] // 2),
        )
        replay(result, space, seed)
        file.parent.mkdir(exist_ok=True)
        tmp = file.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **result)
        tmp.replace(file)
    with np.load(file) as data:
        return replay(data, space, seed)


def tests(df):
    rows = []
    for cohort, g in df.groupby("cohort"):
        winner = g[g.method.eq("separate") & g.updates.eq(STEPS[-1])]
        folds = winner.fold.nunique()
        assert len(winner) == folds * len(SEEDS)
        for base in ("pooled", "empirical", "alternating"):
            control = g[g.method.eq(base) & g.updates.isin([0, STEPS[-1]])]
            for what in ["energy", "contrast_error"]:
                a = winner.groupby("fold")[what].mean()
                b = control.groupby("fold")[what].mean()
                assert a.index.equals(b.index)
                diff = b - a
                rows.append(
                    {
                        "cohort": cohort,
                        "baseline": base,
                        "metric": what,
                        "folds": folds,
                        "wins": (diff > 0).sum(),
                        "separate": a.mean(),
                        "reference": b.mean(),
                        "reduction": diff.mean(),
                        "required": base != "pooled",
                        "passes": (
                            diff.mean() > 0
                            and (cohort != "held_out" or (diff > 0).sum() > folds / 2)
                        ),
                    }
                )
    return pd.DataFrame(rows)


def main(data, basal, train, write):
    configuration()
    torch.set_num_threads(1)
    root = HERE
    source = spaces
    if basal:
        root = HERE.parent / "basal"
        sys.path.insert(0, str(root))
        from cohort import spaces as source
    rows = []
    genes = {}
    check = []
    for sp in source(data):
        sp.validate()
        hold = np.isin(sp.donor, sp.test)
        training = empirical(sp.coord[~hold], sp.labels[~hold], sp.donor[~hold])
        ct = gap(centers(training))
        panels = [("held_out", sp.coord[hold], sp.labels[hold], sp.donor[hold])]
        if not basal:
            panels.extend(external(data, sp))
        by_name = {k: empirical(x, y, d) for k, x, y, d in panels}
        paired = []
        for seed in SEEDS:
            sims = retrieve(root, sp, seed, train)
            for step, arr in sims.items():
                pred = [(z, np.full(64, 1 / 64)) for z in arr]
                for name, target in by_name.items():
                    rows.append(
                        {
                            "fold": sp.name,
                            "cohort": name,
                            "method": "separate",
                            "seed": seed,
                            "updates": step,
                            **measure(target, pred),
                        }
                    )
            direction = gap(sims[STEPS[-1]].mean(1))
            paired.append(direction)
            genes[sp.name + "-" + str(seed)] = pd.Series(
                norm(sp.dual @ direction), index=sp.genes
            )
        a, b = paired
        check.append(
            {
                "fold": sp.name,
                "training_gap": np.linalg.norm(ct),
                "fraction_22": np.linalg.norm(a) / np.linalg.norm(ct),
                "fraction_251": np.linalg.norm(b) / np.linalg.norm(ct),
                "training_cosine_22": norm(a) @ norm(ct),
                "training_cosine_251": norm(b) @ norm(ct),
                "seed_agreement": norm(a) @ norm(b),
            }
        )
    table = pd.DataFrame(rows)
    old = pd.read_csv(root / "diagnostics.csv")
    if basal:
        old["cohort"] = "held_out"
    old["method"] = old.method.replace(
        {"v17": "alternating", "unified_v17": "alternating"}
    )
    assert set(old.method) == {"empirical", "pooled", "alternating"}
    combined = pd.concat([old, table], ignore_index=True)
    group = ["cohort", "method", "updates"]
    avg = (
        combined.drop(columns=["seed"])
        .groupby(group + ["fold"])
        .mean()
        .groupby(level=group)
        .mean()
        .reset_index()
    )
    ranking = tests(combined)
    for name, frame in [
        ("diagnostics", table),
        ("learning", avg),
        ("tests", ranking),
        ("agreement", pd.DataFrame(check)),
        (
            "directions",
            pd.DataFrame(genes)
            .fillna(0)
            .sort_index()
            .rename_axis("gene")
            .reset_index(),
        ),
    ]:
        p = root / ("independent_" + name + ".csv")
        if write:
            frame.to_csv(p, index=False, float_format="%.10g")
        else:
            pd.testing.assert_frame_equal(
                frame, pd.read_csv(p), check_dtype=False, rtol=1e-6, atol=1e-7
            )
    print(ranking.round(5).to_string(index=False))
    print("Qualified on donor tests:", ranking.loc[ranking.required, "passes"].all())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--basal", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    main(args.folder, args.basal, args.train, args.write)
