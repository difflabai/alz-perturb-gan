"""Fit the two paths to exactly the same families, using the archived optimizer."""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from ridge_package import configure


def learner(pg, seed, local):
    if local:
        return pg.trainer(seed, "v21-linear")
    # The original trainer refuses every other wheel. Build the same 16-input
    # networks from the active ALZ configuration while preserving that guard.
    from torch import nn

    from active_release import configuration

    cfg = configuration()
    settings = cfg["variants"]["primary"].copy()
    sigma = settings.pop("prior_sigma")
    recipe = pg.get_recipe("unified_v21", **cfg["settings"], **settings)
    if pg.TRIAL["v21-linear"] != ("v21", "linear", recipe.lr):
        raise ValueError("Different learning rate or recipe")

    def net(n, m):
        return nn.Sequential(nn.Linear(n, 64), nn.LeakyReLU(0.2), nn.Linear(64, m))

    return pg.network(
        seed,
        nn.Sequential(net(recipe.z_dim, 16), nn.Identity()),
        net(16, 1),
        (recipe, sigma),
    )


def retrain(it, a, seed, strict, spec):
    import torch

    from ridge_monitor import Monitor

    if a.shape != (24, 16) or not np.isfinite(a).all() or np.abs(a).max() > 1:
        raise ValueError("Invalid examples")
    pg = it.first.w.pg
    if pg.STEPS != (0, 300, 750, 1200) or it.m.ARM != "v21-linear":
        raise ValueError("Changed search")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x = torch.tensor(a, dtype=torch.float32)
    run = {
        "seed": seed,
        "arm": it.m.ARM,
        "example_hash": it.mix.digest(a),
        "status": "completed",
        "steps": [],
    }
    with torch.random.fork_rng(devices=[]), Monitor(strict).watch() as audit:
        torch.random.default_generator.manual_seed(seed)
        tr = learner(pg, seed, spec["package"] == "local diagnostic")
        rng = pg.stream(seed + 11)
        for i in range(pg.STEPS[-1] + 1):
            if i:
                ix = torch.randint(len(a), (tr.recipe.batch_size,), generator=rng)
                try:
                    tr.step(x.index_select(0, ix))
                except torch.linalg.LinAlgError:
                    run.update(status="LinAlgError", failed_at=i)
                    break
            if i in pg.STEPS:
                if tr.completed_steps != i:
                    raise ValueError("Missing update")
                with torch.no_grad():
                    raw = (
                        tr.sample(len(a), generator=pg.stream(seed + 12))
                        .numpy()
                        .astype(float)
                    )
                if raw.shape != a.shape:
                    raise ValueError("Changed network")
                if not np.isfinite(raw).all():
                    run.update(status="nonfinite", failed_at=i)
                    break
                run["steps"].append({"step": i, "raw": raw.tolist()})
    run["monitor"] = vars(audit)
    return run


def check_inputs(old, example, seed):
    if (
        old["example_hash"] != example
        or old["seed"] != seed
        or old["arm"] != "v21-linear"
    ):
        raise ValueError("Different examples or training configuration")


def same(old, new):
    check_inputs(old, new["example_hash"], new["seed"])
    check_inputs(new, old["example_hash"], old["seed"])
    if len(old["steps"]) > len(new["steps"]):
        raise ValueError("Incomplete replay")
    for i, r in enumerate(old["steps"]):
        item = new["steps"][i]
        if item["step"] != r["step"] or item["raw"] != r["raw"]:
            raise ValueError("Checkpoint drift at update " + str(r["step"]))
    if new["status"] != "completed" or [r["step"] for r in new["steps"]] != [
        0,
        300,
        750,
        1200,
    ]:
        raise ValueError("Failed replay")


def study_inputs(fit, src):
    t, study, _, labels = src
    for k in range(4):
        for job in fit.data.jobs(k):
            _, f, shuffle = job
            tr, te = study.split(k, f)
            group, fam = study.group[tr], study.family[tr]
            if (
                set(fam) & set(study.family[te])
                or k in group
                or set(study.group[te]) != {k}
            ):
                raise ValueError("Contaminated split")
            v = labels[tr]
            if shuffle:
                v = fit.data.scramble(group, v, k)
            x, z, _ = fit.cf.load_scores(k, f, shuffle, tr, te, t)
            yield job, (x, group, fam, v[:, 0]), z, te


def execute(spec, part, k, out, check):
    import iteration_fit as fit
    import iteration_precision as baseline
    from three_base import D, save, stamp

    it = fit.it
    src = fit.data.frozen()
    base = {
        "package": spec,
        "study": D,
        "protocol": stamp(fit.HERE / "RIDGE_PLAN.md"),
        "inputs": stamp(fit.data.P / "inputs.json"),
        "previous": stamp(baseline.P / "lock.json"),
    }
    if part == "failure":
        k = None
    target = out / (part + ("-" + str(k) if k is not None else "") + ".json.gz")
    run = {}
    extra = part.startswith("extra-")
    if extra:
        base["amendment"] = stamp(fit.HERE / "RIDGE_EXTRA.md")
    strict = part.endswith("sensitive")
    for job, input_data, _, _ in study_inputs(fit, src):
        fold, f, shuffle = job
        if k is not None and (fold != k or ((f == 1 and not shuffle) == extra)):
            continue
        src_file = fit.file(*job)
        old = it.read(src_file)["runs"]
        fixes = it.read(baseline.P / "draws" / src_file.name)
        if fixes["release_draws"] != stamp(src_file):
            raise ValueError("Changed previous search")
        changed = fixes["changed"]
        if k is None and not changed:
            continue
        print(part, src_file.name, flush=True)
        # This also authenticates the training data, example identities and previous winners.
        it.run(*input_data, src_file, False, True)
        computed = {}

        def generate(key, a, seed, reference, strict, computed=computed):
            r = retrain(it, a, seed, strict, spec)
            if not strict:
                same(reference, r)
            computed[key] = r
            print(key, r["status"], r["monitor"], flush=True)
            return r, np.asarray(r["steps"][-1]["raw"]) if r[
                "status"
            ] == "completed" else None

        if k is None:

            def original(key, a, seed, old=old, computed=computed, changed=changed):
                rec, raw = it.run_fit(a, seed, old[key])
                if raw is None:
                    fresh, _ = generate(key, a, seed, rec, False)
                    if (
                        key in changed
                        and changed[key]["example_hash"] == fresh["example_hash"]
                    ):
                        same(changed[key], fresh)
                # Keep the original failure to recover downstream inputs.
                return rec, raw

            it.optimize(*input_data, original)

            def downstream(key, a, seed, old=old, computed=computed, changed=changed):
                if key not in changed:
                    return it.run_fit(a, seed, old[key])
                ref = changed[key]
                if key in computed and computed[key]["example_hash"] == it.mix.digest(
                    a
                ):
                    same(ref, computed[key])
                    return ref, np.asarray(ref["steps"][-1]["raw"])
                return generate(key + " (follow-up)", a, seed, ref, False)

            it.optimize(*input_data, downstream)
        else:

            def full(key, a, seed, old=old, changed=changed):
                if key.endswith("-" + it.FIXED):
                    return it.run_fit(a, seed, old[key])
                return generate(key, a, seed, changed.get(key, old[key]), strict)

            it.optimize(*input_data, full)
            if len(computed) != 8:
                raise ValueError("Missing fits")
        run[src_file.name] = computed
    if not run or (k is not None and len(run) != (3 if extra else 1)):
        raise ValueError("Incomplete comparison")
    save(target, dict(**base, part=part, fold=k, runs=run), check)
    print(target.name, stamp(target), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("wheel", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument(
        "part",
        choices=(
            "failure",
            "ordinary",
            "sensitive",
            "extra-ordinary",
            "extra-sensitive",
        ),
    )
    cli.add_argument("fold", nargs="?", type=int, choices=range(4))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if (args.part == "failure") != (args.fold is None):
        cli.error("Pass fold except when checking original failures")
    with tempfile.TemporaryDirectory() as work:
        spec = configure(args.wheel.resolve(), Path(work).resolve())
        execute(spec, args.part, args.fold, args.out.resolve(), args.check)
