"""Freeze new preferences and predictions before examining the held outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from particlegan import get_recipe

from iteration_scope import local_imports, require_local

with local_imports():
    import rank_transfer_fit as f
    import rank_transfer_patch as patch
    import rank_transfer_precision as precise
    import rank_transfer_round as scoreboard
require_local(f, patch, precise, scoreboard)
src = f.src
P = f.P
HERE = src.HERE
MODEL = P / "models"
OPTIONS = ("release", "spacing", *precise.VERSIONS)
KEYS = ("scope", "method", "run", "step")
SOURCES = (
    Path(__file__),
    HERE / "RANK_TRANSFER_EVIDENCE.md",
    HERE / "rank_transfer_round.py",
    HERE / "RANK_TRANSFER_PRECISION.md",
    HERE / "rank_transfer_precision.py",
    HERE / "RANK_TRANSFER_FIX.md",
    HERE / "rank_transfer_fit.py",
    HERE / "rank_transfer_patch.py",
    src.PROOF,
)
TABLES = (
    "starts",
    "training_pairs",
    "runs",
    "proposals",
    "preferences",
    "predictions",
    "synthetic",
)
LOCK = P / "frozen.json"


def compact(x):
    if not np.isfinite(x):
        raise ValueError("Invalid number")
    return format(x, ".17g")


def vector(x):
    if x.shape != (16,):
        raise ValueError("Wrong preference length")
    return dict(zip(src.FEATURES, map(compact, x), strict=True))


def group(scope, method, run="", step=""):
    return {"scope": scope, "method": method, "run": str(run), "step": str(step)}


def cut(scores, k):
    """Inputs in parent-ID order. Include both exact and fractional boundary picks."""
    a = np.asarray(scores, dtype=float).round(12)
    if a.ndim != 1 or not np.isfinite(a).all() or not 0 < k <= len(a):
        raise ValueError("Check shortlist")
    order = np.argsort(-a, kind="stable")
    edge = a[order[k - 1]]
    share = (k - int(sum(a > edge))) / int(sum(a == edge))
    return [
        (
            i,
            {
                "rank": r + 1,
                "score": format(a[i], ".12f"),
                "picked": r < k,
                "share": compact(share if a[i] == edge else float(a[i] > edge)),
            },
        )
        for r, i in enumerate(order)
    ]


def coordinates(data):
    return {p.name: src.digest(p) for p in data}


def locked():
    src.locked()
    record = json.loads(LOCK.read_bytes())
    if record["inputs"] != coordinates(SOURCES) or record["lists"] != coordinates(
        [P / (t + ".csv") for t in TABLES]
    ):
        raise ValueError("Changed inputs or frozen lists")
    if record["held"] != src.HELD or set(record["checkpoints"]) != set(OPTIONS):
        raise ValueError("Wrong experiment")
    for mode, logs in record["checkpoints"].items():
        folder = MODEL / mode
        if logs != coordinates(sorted(folder.glob("*.json"))):
            raise ValueError("Training receipt changed")
        for name in logs:
            task = json.loads((folder / name).read_bytes())
            for entry in task["records"]:
                p = folder / f.name(task["scope"], task["seed"], entry["step"])
                if src.digest(p) != entry["params"]:
                    raise ValueError("Changed generator")
    scoreboard.register(src.read(P / "predictions.csv"), True)
    return record


def initial_spread(elite, seed):
    """Use the released quantizer to compare the two first-batch spacings."""
    cfg = f.active_release.configuration()
    recipe = get_recipe(cfg["recipe"], **cfg["settings"])
    q = recipe.make_prior_regularizer()
    x = torch.tensor(elite, dtype=torch.float32)
    b = x[torch.randint(24, (recipe.batch_size,), generator=f.stream(seed + 11))]
    q.update_quantizer(b)
    c = q.proto_c

    def stats(dist):
        nearest = dist.fill_diagonal_(float("inf")).amin(dim=1)
        pos = nearest[nearest > 1e-7 * float(nearest.max().clamp_min(1e-30))]
        gap = float(pos.median()) if len(pos) else 0.0
        var = (
            0.25 * gap**2 / (c.shape[1] + 2)
            if len(pos)
            else float(b.var(dim=0, unbiased=False).mean().clamp_min(1e-24)) / len(c)
        )
        return gap, max(var, 1e-24)

    old, u = stats(torch.cdist(c, c))
    direct, v = stats(torch.cdist(c, c, compute_mode="donot_use_mm_for_euclid_dist"))
    if not np.isclose(float(q.proto_var.median()), u, atol=0, rtol=1e-6):
        raise ValueError("Initial spread disagrees")
    return {
        "distinct_centers": len(torch.unique(c, dim=0)),
        "median_release": compact(old),
        "median_direct": compact(direct),
        "variance_release": compact(u),
        "variance_direct": compact(v),
    }


def log_for(path, mode, scope, seed, elite, pairs):
    obj = json.loads(path.read_bytes())
    expected = (
        precise.proof(mode)
        if mode in precise.VERSIONS
        else (patch.proof() if mode == "spacing" else None)
    )
    if obj.get("diagnostic") != expected:
        raise ValueError("Wrong version")
    if (obj["scope"], obj["seed"], obj["pairs"], obj["examples"], obj["source"]) != (
        scope,
        seed,
        len(pairs),
        src.sha(elite.tobytes()),
        f.fingerprint(),
    ):
        raise ValueError("Wrong training data or code")
    end = obj.get("failed_at", max(f.STEPS) + 1)
    if (
        (obj["status"] == "ok") != ("failed_at" not in obj)
        or ("failed_at" in obj and end > max(f.STEPS))
        or obj["status"]
        not in {"ok", "_LinAlgError", "LinAlgError", "FloatingPointError"}
        or not 0 <= end <= max(f.STEPS) + 1
    ):
        raise ValueError("Invalid stopping rule")
    if [r["step"] for r in obj["records"]] != [s for s in f.STEPS if s < end]:
        raise ValueError("Incomplete generator history")
    return obj


def draws(root, mode, scope, seed, elite, pairs, write):
    dest = MODEL / mode
    task = f"{scope}-{seed}.json"
    base = dest if root is None else root
    obj = log_for(base / task, mode, scope, seed, elite, pairs)
    output = {}
    for r in obj["records"]:
        step = r["step"]
        name = f.name(scope, seed, step)
        v = f.restore(base / name, seed, r["params"])
        if src.sha(v.tobytes()) != r["draws"] or not np.array_equal(
            r.pop("samples", v), v
        ):
            raise ValueError("Saved model did not reproduce the original draws")
        output[step] = v
        if write:
            src.write(dest / name, (base / name).read_bytes(), False)
        elif base != dest and src.digest(dest / name) != r["params"]:
            raise ValueError("Different weights")
    src.store_json(dest / task, obj, not write)
    return obj, output


def alternatives(seed, elite):
    plain = np.random.default_rng(f.BASE + seed + 1000)
    jitter = np.random.default_rng(f.BASE + seed + 2000)
    local = elite[jitter.integers(0, 24, 24)] + jitter.normal(0, 0.1, elite.shape)
    return {
        "random": plain.uniform(-1, 1, size=elite.shape),
        "local": np.clip(local, -1, 1),
    }


def valid(raw, scope):
    v = f.project(np.clip(raw, -1, 1), scope)
    nonzero = np.where(np.linalg.norm(v, axis=1) > f.TOL)[0]
    return v[nonzero], nonzero


def pick(z, w, start, raw, scope):
    v, ids = valid(raw, scope)
    if not len(v):
        return {}, [], {}
    # Stacking the best starter first protects it on an exact tie.
    scores, margin, order = f.quality(z, w, np.vstack([start[0], v]))
    best = order[0]
    gen = next(i for i in order if i)

    def get(i):
        return (
            (f.unit(start[0]), "starter")
            if i == 0
            else (f.unit(v[i - 1]), str(ids[i - 1] + 1))
        )

    stats = {
        "distinct": len(np.unique(v, axis=0)),
        "clipped": int(np.sum(np.abs(raw[:, f.active(scope)]) > 1)),
        "used": len(ids),
    }
    log = [
        dict(
            proposal=int(j + 1),
            retained=bool(i == best),
            best_new=bool(i == gen),
            agreement=compact(scores[i]),
            margin=compact(margin[i]),
            **vector(v[i - 1]),
        )
        for i, j in enumerate(ids, 1)
    ]
    return {"": get(best), "_only": get(gen)}, log, stats


def simple(scope, z, w, elite):
    effect = z.T @ w
    ridge = np.linalg.solve(np.eye(16) + z.T @ (w[:, None] * z), effect)
    base = {
        "starter": elite[0],
        "mean_elite": elite.mean(0),
        "difference": effect,
        "ridge": ridge,
    }
    if scope in {"both", "synthetic"}:
        base.update(equal=np.ones(16))
        base.update(dict(zip(src.FEATURES, np.eye(16), strict=True)))
    if scope == "synthetic":
        base["truth"] = f.synthetic()[-1]
    return {m: f.unit(v) for m, v in base.items() if np.linalg.norm(v) > f.TOL}


def synth_inputs():
    _, _, x, labels, truth = f.synthetic()
    z, w, _ = f.pair_data(x, labels, np.arange(len(labels)))
    return x, labels, truth, z, w


def record(tables, g, v, selection, z, w, held, control):
    roster, x, enrolled = held
    if v is None:
        scores = enrolled
    else:
        if np.linalg.norm(v) <= f.TOL:
            raise ValueError("No average direction")
        a, m, _ = f.quality(z, w, v[None, :])
        tables["preferences"].append(
            dict(
                **g,
                chosen=selection,
                agreement=compact(a[0]),
                margin=compact(m[0]),
                **vector(v),
            )
        )
        if g["scope"] == "synthetic":
            xx, y, truth, zz, ww = control
            accuracy, _, _ = f.quality(zz, ww, v[None, :])
            tables["synthetic"].append(
                dict(
                    **g,
                    train=compact(a[0]),
                    test=compact(accuracy[0]),
                    cosine=compact(f.unit(v) @ truth),
                    signs=int(np.sum((xx @ v >= 0) == (y == "pass"))),
                    n=len(y),
                )
            )
            return
        scores = x @ v
    for i, out in cut(scores, src.SLOTS[src.HELD]):
        item = roster[i]
        tables["predictions"].append(
            dict(
                **g,
                **out,
                parent=item["parent"],
                name=item["name"],
                trial=item["trial"],
            )
        )


def best_two(choices):
    if set(choices) != set(f.SEEDS):
        return None
    return np.mean([choices[s][0] for s in f.SEEDS], axis=0), "|".join(
        choices[s][1] for s in f.SEEDS
    )


def run_scope(scope, roots, tables, held, control, write):
    z, w, pairs, start, elite = f.inputs(scope)
    a, m, order = f.quality(z, w, start)
    tables["starts"].extend(
        dict(
            scope=scope,
            original=int(i + 1),
            rank=j + 1,
            elite=j < 24,
            agreement=compact(a[i]),
            margin=compact(m[i]),
            **vector(start[i]),
        )
        for j, i in enumerate(order)
    )
    tables["training_pairs"].extend(
        {
            "scope": scope,
            "source": d,
            "positive": i,
            "negative": j,
            "weight": compact(ww),
        }
        for (d, i, j), ww in zip(pairs, w, strict=True)
    )
    for method, v in simple(scope, z, w, elite).items():
        record(tables, group(scope, method), v, "", z, w, held, control)
    if scope == "both":
        record(tables, group(scope, "enrolled"), None, "", z, w, held, control)
    banks = {}
    receipts = {}

    def scheduled(mode):
        return scope in {"both", "synthetic"} or any(
            receipts[mode, s]["status"] != "ok" for s in f.SEEDS
        )

    beginning = {}
    spreads = {seed: initial_spread(elite, seed) for seed in f.SEEDS}
    for mode, root in roots.items():
        parent = precise.VERSIONS.get(mode)
        if parent and not scheduled(parent):
            continue
        for seed in f.SEEDS:
            spread = spreads[seed]
            info, samples = draws(root, mode, scope, seed, elite, pairs, write)
            receipts[mode, seed] = info
            if parent:
                precise.compare(receipts[parent, seed], info)
            if 0 in samples and not np.array_equal(
                samples[0], beginning.setdefault(seed, samples[0])
            ):
                raise ValueError("Different initial generator")
            tables["runs"].append(
                dict(
                    scope=scope,
                    version=mode,
                    seed=seed,
                    examples=info["examples"],
                    distinct=len(np.unique(elite, axis=0)),
                    status=info["status"],
                    failed_at=info.get("failed_at", ""),
                    checkpoints=len(samples),
                    **spread,
                )
            )
            for step, bank in samples.items():
                banks.setdefault((mode, step), {})[seed] = bank
    for seed in f.SEEDS:
        for method, bank in alternatives(seed, elite).items():
            banks.setdefault((method, ""), {})[seed] = bank
    for (method, step), draw in banks.items():
        choices = {}
        for seed, raw in draw.items():
            offers, proposals, diagnostics = pick(z, w, elite, raw, scope)
            for p in proposals:
                tables["proposals"].append(
                    dict(**group(scope, method, seed, step), **diagnostics, **p)
                )
            for suffix, chosen in offers.items():
                key = method + suffix
                choices.setdefault(key, {})[seed] = chosen
                record(
                    tables, group(scope, key, seed, step), *chosen, z, w, held, control
                )
        for key, picks in choices.items():
            pooled = best_two(picks)
            if pooled is not None:
                record(
                    tables,
                    group(scope, key, "both", step),
                    *pooled,
                    z,
                    w,
                    held,
                    control,
                )


def freeze(roots, write=False, scopes=f.SCOPES):
    if (
        tuple(roots) != OPTIONS
        or write
        and None in roots.values()
        or len({v for v in roots.values() if v is not None}) not in {0, len(OPTIONS)}
    ):
        raise ValueError("Expected separate fits")
    f.setup()
    roster, _ = src.locked()
    held = f.make_blocks(roster)[src.HELD]
    control = synth_inputs()
    tables = {k: [] for k in TABLES}
    for scope in scopes:
        run_scope(scope, roots, tables, held, control, write)
        print(src.HELD, scope, len(tables["preferences"]), "choices", flush=True)
    if scopes != f.SCOPES:
        return tables
    for name, values in tables.items():
        src.save(P / (name + ".csv"), values, not write)
    for mode in OPTIONS:
        expect = set()
        for row in tables["runs"]:
            if row["version"] != mode:
                continue
            expect.add(f"{row['scope']}-{row['seed']}.json")
            expect.update(
                f.name(row["scope"], row["seed"], s)
                for s in f.STEPS[: row["checkpoints"]]
            )
        if expect != {p.name for p in (MODEL / mode).iterdir()}:
            raise ValueError("Unexpected files in " + mode)
    scoreboard.register(tables["predictions"], not write)
    receipt = {
        "held": src.HELD,
        "inputs": coordinates(SOURCES),
        "lists": coordinates([P / (t + ".csv") for t in TABLES]),
        "checkpoints": {
            m: coordinates(sorted((MODEL / m).glob("*.json"))) for m in OPTIONS
        },
        "versions": {
            "release": f.active_release.WHEEL_SHA256,
            "spacing": patch.proof(),
            **{m: precise.proof(m) for m in precise.VERSIONS},
        },
    }
    src.store_json(LOCK, receipt, not write)
    locked()
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wheel", required=True, type=Path)
    cli.add_argument(
        "--from-fits",
        nargs=4,
        type=Path,
        metavar=("RELEASE", "SPACING", "PRECISION", "COMBINED"),
    )
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.write and not args.from_fits:
        cli.error("Supply all four model folders to write new predictions")
    f.active_release.audit(args.wheel)
    sources = dict(zip(OPTIONS, args.from_fits or [None] * 4, strict=True))
    freeze(sources, args.write)
