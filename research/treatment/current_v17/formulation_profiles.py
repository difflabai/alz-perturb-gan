"""Check training curves on held donors and rebuild the profile supplied to CellGemma."""

import argparse
import copy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import formulation_fit as fit
require_local(fit, fit.c)
D, HERE, P, c, active = fit.D, fit.HERE, fit.P, fit.c, fit.active
SEEDS, STEPS, NEW, OLD, TISSUE = fit.SEEDS, fit.STEPS, fit.NEW, fit.OLD, fit.TISSUE
read, publish, stamp = c.read, c.publish, c.stamp
DIR = P / "models"
LOCK = P / "profiles.json"
TYPES = ("formation", "breakdown", "bone") if D == "osteo" else (TISSUE,)
INPUT = "bone" if D == "osteo" else TISSUE


def groups(space, meta):
    def weights(train, test):
        if set(train) & set(test):
            raise ValueError("Overlapping donors")
        q = copy.copy(space)
        q.train, q.test = train, test
        if meta is None:
            w = c.donor_weights(q)
        else:
            with local_imports():
                import age_fit as age
            w = c.balanced(len(q.labels), age.strata(q, meta))
        if (
            not np.allclose(w.sum(axis=1), 1)
            or not np.isfinite(w).all()
            or (w < 0).any()
            or w[:, np.isin(space.donor, test)].any()
            or w[1 - space.labels, np.arange(len(space.labels))].any()
        ):
            raise ValueError("Incorrect group assignment")
        return w

    return weights(space.train, space.test), weights(space.test, space.train)


def contrast(v):
    if v.shape[0] != 2:
        raise ValueError("Expected both groups")
    return v[1] - v[0]


def gap(u, v):
    return float(np.linalg.norm(contrast(u) - contrast(v)))


def check(draw):
    if draw["status"].item() != "completed":
        raise ValueError("Incomplete fit. Retain failure and stop before scoring")
    for step in STEPS:
        v = draw[f"support_{step}"]
        if (
            v.shape != (2, 64, 8)
            or not np.isfinite(v).all()
            or list(draw[f"counts_{step}"]) != [32 * step] * 2
        ):
            raise ValueError("Incorrect support")
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        gen = fit.lf.Conditional(16, 8)
        gen.net.load_state_dict(
            {k: torch.from_numpy(draw["net." + k]) for k in gen.net.state_dict()}
        )
        z = torch.from_numpy(draw["centers"])
        if z.shape != (64, 16):
            raise ValueError("Particle count")
        y = np.stack(
            [
                gen(z, torch.full((len(z),), k, dtype=torch.long)).numpy()
                for k in range(2)
            ]
        )
        np.testing.assert_array_equal(y, draw[f"support_{STEPS[-1]}"])


def score(space, meta, tissue, data):
    w, hold = groups(space, meta)
    seen = w @ space.coord
    target = hold @ space.coord
    counts = lambda x: len(np.unique(space.donor[x.sum(0) > 0]))
    fixed = {
        "tissue": tissue,
        "fold": space.name,
        "training": counts(w),
        "held": counts(hold),
    }
    yield dict(**fixed, arm="measured", step=0, seed="both", distance=gap(seen, target))
    for arm in (OLD, NEW):
        for seed in SEEDS:
            check(data[arm][seed])
        for step in STEPS:
            par = []
            for seed in SEEDS:
                pred = data[arm][seed][f"support_{step}"].astype(float).mean(1)
                par.append(pred)
                yield dict(
                    **fixed,
                    arm=arm,
                    step=step,
                    seed=str(seed),
                    distance=gap(pred, target),
                )
            yield dict(
                **fixed,
                arm=arm,
                step=step,
                seed="both",
                distance=gap(np.mean(par, axis=0), target),
            )


def raw(cache, source, root, probe):
    data = {}
    metadata = {}
    for seed in SEEDS:
        for sp, path, meta in fit.tissue_models(cache, seed):
            if probe:
                baseline = fit.records(sp, seed, path, meta)[1]
                fresh = baseline
            else:
                fresh, baseline = fit.read_state(root, sp, seed, path, meta)
            tag = TISSUE, sp.name
            if tag in metadata and metadata[tag][0].signature() != sp.signature():
                raise ValueError("Split mismatch")
            metadata[tag] = (sp, meta)
            for arm, state in ((NEW, fresh), (OLD, baseline)):
                data.setdefault(tag, {}).setdefault(arm, {})[seed] = state
    if D == "osteo":
        with local_imports():
            import reconstruction_data as rd
        require_local(rd)
        for sp, *_ in rd.setups(source):
            tag = "breakdown", sp.name
            metadata[tag] = (sp, None)
            for arm in (NEW, OLD):
                for seed in SEEDS:
                    model = fit.read_archive(
                        fit.label_lock.file(arm, sp.name, seed), sp, arm, seed
                    )
                    data.setdefault(tag, {}).setdefault(arm, {})[seed] = model
    if len(metadata) != fit.N + (3 if D == "osteo" else 0):
        raise ValueError("Missing fits")
    return data, metadata


def projection(source, cache, data, arm):
    def selected(sp, paths):
        key = "breakdown" if D == "osteo" else TISSUE
        blocks = data[key, sp.name][arm]
        if any(
            sp.signature() != data[key, sp.name][OLD][s]["training_sha256"].item()
            for s in SEEDS
        ):
            raise ValueError("Unmatched projections")
        return np.mean(
            [blocks[s][f"support_{c.FINAL}"].astype(float).mean(axis=1) for s in SEEDS],
            axis=0,
        )

    with (
        patch.object(c, "configuration", active.configuration),
        patch.object(fit.lf, "configuration", active.configuration),
        patch.object(c, "group_predictions", selected),
    ):
        table = c.average(source, cache)
    base = read(c.ROOT / "cell_state" / "profiles.csv.gz").set_index("gene").reference
    return table[list(c.PAIRS)], c.transfer(table, base)


def formation(cache, whole, data, arm):
    with local_imports():
        import formation_bridge as bridge
    require_local(bridge)
    fp = bridge.p
    hist, genes = fp.frozen()
    x, _, g = fp.f.data(cache)
    np.testing.assert_array_equal(g, genes)
    for job in fp.f.jobs():
        if not job[0].endswith("-16"):
            continue
        space, u, mask = fp.f.space(x, g, job)
        beta = c.coefficient(space.coord[mask].astype(float), u[mask])
        vals = []
        for seed in SEEDS:
            z = data["formation", space.name][arm][seed][f"support_{c.FINAL}"]
            vals.append(contrast(z.astype(float).mean(axis=1)) @ beta)
        value = np.mean(vals, axis=0)
        if arm == OLD:
            np.testing.assert_array_equal(
                value, hist[space.name][f"generated_{c.FINAL}"]
            )
        hist[space.name][f"generated_{c.FINAL}"] = value
    # The same ranked reference distribution is reused for both matched profiles.
    with (
        patch.object(fp, "frozen", return_value=(hist, genes)),
        patch.object(
            bridge,
            "read",
            side_effect=lambda path: (
                whole.reset_index() if path == c.OUT / "profiles.csv.gz" else read(path)
            ),
        ),
    ):
        diff, form, control = bridge.profiles(cache)
    return diff, form, control


def validate(name, diff, controls, profiles, arm):
    folder = c.OUT
    if D == "osteo" and name != "bone":
        folder = HERE / "formation_bridge" / name
    original = read(folder / "profiles.csv.gz").set_index("gene", verify_integrity=True)
    pd.testing.assert_frame_equal(
        original[controls], profiles[controls], check_exact=True
    )
    if diff is not None:
        q = folder if name != "formation" else folder.parent
        source = read(q / "differences.csv.gz").set_index("gene", verify_integrity=True)
        pd.testing.assert_frame_equal(
            source[[k for k in controls if k != "reference"]],
            diff[[k for k in controls if k != "reference"]],
            check_exact=True,
        )
    if not np.isfinite(profiles.to_numpy()).all() or len(profiles) < 1000:
        raise ValueError("Profile coverage")
    if arm == NEW:
        np.testing.assert_array_equal(
            np.sort(original.generated), np.sort(profiles.generated)
        )


def build(source, cache, data, arm):
    diff, profiles = projection(source, cache, data, arm)
    result = {INPUT: (diff, profiles)}
    if D == "osteo":
        d, f, b = formation(cache, profiles, data, arm)
        result.update(formation=(d, f), breakdown=(None, b))
    controls = list(c.CONTEXTS if arm == OLD else c.CONTEXTS[:-1])
    for name, (table, ranked) in result.items():
        validate(name, table, controls, ranked, arm)
    return result


def proof():
    files = [
        fit.PLAN,
        Path(__file__),
        HERE / "formulation_fit.py",
        HERE / "active_models.csv",
        HERE / "active_receipts.py",
        HERE / "active_tissues.py",
        HERE / "context_data.py",
        c.OUT / "profiles.json",
        HERE.parent / "formulation.active.json",
    ]
    if D == "osteo":
        files.extend(
            [
                HERE / "formation_bridge.py",
                HERE / "formation_bridge" / "request.json",
                HERE / "formation_profiles.py",
            ]
        )
    return {
        "project": D,
        "files": {str(k.relative_to(HERE.parent)): stamp(k) for k in files},
        "outputs": {
            str(k.relative_to(P)): stamp(k)
            for k in sorted(
                [
                    P / "held.csv",
                    *DIR.glob("*.npz"),
                    *P.glob("*/profiles.csv.gz"),
                    *P.glob("*/differences.csv.gz"),
                ]
            )
        },
    }


def frozen():
    if json.loads(LOCK.read_text()) != proof():
        raise ValueError("Changed formulation outputs")
    return {
        k: read(P / k / "profiles.csv.gz").set_index("gene", verify_integrity=True)
        for k in TYPES
    }


def run(source, cache, root, check, probe):
    c.frozen()
    data, meta = raw(cache, source, root, probe)
    curves = []
    for key, (space, extra) in meta.items():
        curves.extend(score(space, extra, key[0], data[key]))
        if key[0] == TISSUE and not probe:
            for seed in SEEDS:
                src = fit.file(root, space.name, seed)
                dst = DIR / src.name
                if check:
                    if stamp(dst) != stamp(src):
                        raise ValueError("Archive changed")
                else:
                    DIR.mkdir(exist_ok=True, parents=True)
                    dst.write_bytes(src.read_bytes())
    with local_imports():
        build(source, cache, data, OLD)
        print(D, len(curves), "held measurements, baseline reconstructed", flush=True)
        if probe:
            return
        new = build(source, cache, data, NEW)
    for k, (diff, values) in new.items():
        if diff is not None:
            publish(P / k / "differences.csv.gz", diff.reset_index(), check)
        publish(P / k / "profiles.csv.gz", values.reset_index(), check)
    publish(P / "held.csv", pd.DataFrame(curves), check)
    publish(LOCK, proof(), check)
    frozen()
    print(D, "v17 verified", list(new), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--wheel", type=Path, required=True)
    cli.add_argument("--root", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--probe", action="store_true")
    args = cli.parse_args()
    fit.setup(args.wheel)
    if not args.root and not (args.check or args.probe):
        cli.error("Use external fits")
    run(args.source, args.cache, args.root or DIR, args.check, args.probe)
