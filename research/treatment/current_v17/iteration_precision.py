"""Retain all original proposals. Retrain only failed fits or changed descendants."""

import argparse
import json
import tempfile
from pathlib import Path

import pandas as pd

from precision_package import SOURCE, prepare
from three_base import HERE, save, stamp, table

ROOT = HERE / "iteration"
P = ROOT / "precision"
FIX = "Precision repair"
STATIC = "Precision fixed examples"
SHUFFLED = "Precision shuffled"
CHECK = "Precision round "
ROUND = HERE.parents[1] / "rounds/2026-12-20-precision"


def changed_record(it, prev, examples, seed, existing):
    converted = None
    if existing is not None:
        if existing["source"] != SOURCE or "wheel" in existing:
            raise ValueError("Missing local source receipt")
        converted = existing.copy()
        converted["wheel"] = converted.pop("source")["base_wheel"]
    rec, raw = it.run_fit(examples, seed, converted)
    if rec.pop("wheel") != SOURCE["base_wheel"]:
        raise ValueError("Wrong base wheel")
    rec["source"] = SOURCE
    if prev["example_hash"] == rec["example_hash"] and prev["status"] != "completed":
        before = [v for v in prev["steps"] if v["step"] < prev["failed_at"]]
        if rec["steps"][: len(before)] != before:
            raise ValueError("Unexpected change before the previous failure")
    return rec, raw


def solve(it, original, x, g, fam, y, target, refit, check):
    old = it.read(original)
    # Verify the complete released trace from training data before sharing any successful fit.
    it.run(x, g, fam, y, original, False, True)
    new = refit and (check or not target.exists())
    saved = None if new else it.read(target)
    repair = {}
    audit = []

    def fit(key, examples, seed):
        prev = old["runs"][key]
        same = prev["example_hash"] == it.mix.digest(examples)
        if same and prev["status"] == "completed":
            rec, raw = it.run_fit(examples, seed, prev)
            mode = "Reused"
        else:
            rec, raw = changed_record(
                it, prev, examples, seed, None if new else saved["changed"][key]
            )
            repair[key] = rec
            mode = "Recomputed" if same else "Different examples"
        audit.append(
            {
                "slot": key,
                "mode": mode,
                "before": prev["status"],
                "failed_at": prev.get("failed_at"),
                "after": rec["status"],
                "new_failure": rec.get("failed_at"),
            }
        )
        return rec, raw

    winners, _, log = it.optimize(x, g, fam, y, fit)
    out = {"release_draws": stamp(original), "source": SOURCE, "changed": repair}
    save(target, out, check or not new)
    return winners, log, pd.DataFrame(audit)


def receipt():
    files = [
        HERE / n
        for n in [
            "PRECISION_PLAN.md",
            "iteration_precision.py",
            "precision_package.py",
            "numerics/pg019-burg.diff",
        ]
    ]
    files += [ROOT / "lock.json"] + [
        P / n
        for n in [
            "scores.csv.gz",
            "training.csv",
            "choices.csv.gz",
            "fits.csv",
            "weights.csv.gz",
        ]
    ]
    original = {f.name for f in (ROOT / "draws").glob("*.gz")}
    repaired = sorted((P / "draws").glob("*.gz"))
    if len(original) != 16 or original != {f.name for f in repaired}:
        raise ValueError("Incomplete paired fits")
    return {str(f.relative_to(HERE)): stamp(f) for f in files + repaired}


def verify(t, old):
    if json.loads((P / "lock.json").read_text()) != receipt():
        raise ValueError("Changed precision check")
    z = table(P / "scores.csv.gz")
    c, ids = old.select(t, z)
    save(P / "choices.csv.gz", c, True)
    save(ROUND / "picks.json", ids, True)
    return z, c


def run(only, refit, check):
    import iteration_fit as fit

    it, data = fit.it, fit.data
    t, study, _, labels = data.frozen()
    held, training, detailed, weights = {}, {}, {}, {}
    for k in only or range(4):
        for job in data.jobs(k):
            _, f, sh = job
            src = fit.file(*job)
            tr, te = study.split(k, f)
            g, fam = study.group[tr], study.family[tr]
            if (
                set(fam) & set(study.family[te])
                or k in g
                or set(study.group[te]) != {k}
            ):
                raise ValueError("Families must be separated")
            v = labels[tr]
            if sh:
                v = data.scramble(g, v, k)
            x, z, _ = fit.cf.load_scores(k, f, sh, tr, te, t)
            print(src.name, flush=True)
            rules, log, trace = solve(
                it, src, x, g, fam, v[:, 0], P / "draws" / src.name, refit, check
            )
            info = {"fold": k, "fraction": f, "shuffled": sh}
            training[job] = log.assign(**info)
            detailed[job] = trace.assign(**info)
            weights[job] = pd.DataFrame(
                [
                    dict(rule=name, feature=key, weight=u, **info)
                    for name, w in rules.items()
                    for key, u in zip(data.FEATURES, w, strict=True)
                ]
            )
            ix = (
                {SHUFFLED: it.PG}
                if sh
                else {
                    FIX: it.PG,
                    STATIC: it.FIXED,
                    **{CHECK + str(i): it.label(it.PG, i) for i in range(1, 4)},
                    **{
                        FIX + " " + str(seed): it.PG + " " + str(seed)
                        for seed in it.m.SEEDS
                    },
                }
            )
            block = pd.DataFrame(
                {name: z @ rules[method] for name, method in ix.items()}
            )
            held[job] = block.assign(key=t.key.iloc[te].to_numpy(), fraction=f, fold=k)
    if only:
        return
    prev = table(ROOT / "scores.csv.gz")
    keys = ["key", "fold", "fraction"]
    z = prev.copy()
    for sh in (False, True):
        frames = pd.concat(
            [df for (_, _, s), df in held.items() if s == sh], ignore_index=True
        )
        z = z.merge(frames, on=keys, how="left", validate="1:1", sort=False)
    if (
        len(prev) != len(z)
        or not z[prev.columns].equals(prev)
        or (z.fraction.eq(1) != z[SHUFFLED].notna()).any()
    ):
        raise ValueError("Inconsistent trial catalog")
    choices, ids = fit.old.select(t, z)
    if not table(ROOT / "choices.csv.gz").equals(
        choices[choices.rule.isin(prev.columns)].reset_index(drop=True)
    ):
        raise ValueError("Released choices changed")
    meta = {
        "title": "Checking a local numerical repair",
        "source": "research/treatment/current_v17/PRECISION_PLAN.md",
        "design": "The previous reference rows are repeated for comparison. This diagnostic adds no measurements.",
        "endpoint": fit.old.ENDPOINT
        + ". The incomplete primary fits remain in the first comparison.",
    }
    for dest, value in [
        (P / "training.csv", pd.concat(training.values(), ignore_index=True)),
        (P / "fits.csv", pd.concat(detailed.values(), ignore_index=True)),
        (P / "weights.csv.gz", pd.concat(weights.values(), ignore_index=True)),
        (P / "scores.csv.gz", z),
        (P / "choices.csv.gz", choices),
        (ROUND / "round.json", meta),
        (ROUND / "picks.json", ids),
    ]:
        save(dest, value, check)
    save(P / "lock.json", receipt(), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", type=int, nargs="+", choices=range(4))
    p.add_argument("--wheel", type=Path)
    p.add_argument("--refit", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.refit != bool(args.wheel):
        p.error("--refit and --wheel are required together")
    with tempfile.TemporaryDirectory() as tmp:
        if args.refit:
            prepare(args.wheel, Path(tmp).resolve())
        run(args.only, args.refit, args.check)
