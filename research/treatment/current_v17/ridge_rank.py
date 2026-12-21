"""Replay frozen numerical choices without loading the held-out outcomes."""

import argparse
import json

import numpy as np
import pandas as pd

import iteration_fit as fit
from iteration_fit import it
from iteration_scope import local_imports, require_local

with local_imports():
    import active_release as active
    import iteration_precision as old
    import ridge_train as new
    from precision_package import FIX
    from three_base import HERE, D, save, stamp, table

require_local(fit, it, old, new, active)
P = HERE / "ridge"
ROUND = HERE.parents[1] / "rounds/2026-12-21-ridge"
ORD = "ParticleGAN 0.19.1"
SENS = "Earlier precision switch"
MODES = {"ordinary": ORD, "sensitive": SENS}
SH = " shuffled"
CHECKS = [
    it.PG,
    old.FIX,
    it.BASE,
    old.STATIC,
    "First logistic",
    "Forest",
    "Joint Full forest",
    "Minimum Full forest",
    "Stack logistic",
]
PACKAGE = {"package": active.RELEASE, "wheel": active.WHEEL_SHA256, "prior": FIX}


def load(folder, part, k):
    path = folder / (part + ("-" + str(k) if k is not None else "") + ".json.gz")
    v = it.read(path)
    runs = v.pop("runs")
    expected = {
        "part": part,
        "fold": k,
        "study": D,
        "package": PACKAGE,
        "inputs": stamp(fit.data.P / "inputs.json"),
        "previous": stamp(old.P / "lock.json"),
        "protocol": stamp(HERE / "RIDGE_PLAN.md"),
    }
    if part.startswith("extra-"):
        expected.update(amendment=stamp(HERE / "RIDGE_EXTRA.md"))
    if v != expected:
        raise ValueError("Different release or inputs")
    if k is not None:
        names = {
            fit.file(*j).name
            for j in fit.data.jobs(k)
            if (j[1] != 1 or j[2]) == part.startswith("extra-")
        }
        if set(runs) != names:
            raise ValueError("Missing split")
    return runs


def monitor_summary(rec, sensitive):
    a = rec["monitor"]
    n = 1200 if rec["status"] == "completed" else rec["failed_at"]
    if (
        a["strict"] != sensitive
        or a["routes"] != n
        or a["geometric_checks"] != n
        or a["singular"] + a["pullbacks"] != n
        or a["calls"] != a["pullbacks"]
        or a["changes"] != (a["silent"] if sensitive else 0)
        or a["diagonals"] != 1024 * a["calls"]
        or not (
            0 <= a["silent"] <= a["lost_calls"] <= a["calls"]
            and a["lost_calls"] <= a["lost"] <= a["diagonals"]
            and a["lost_calls"] - a["silent"]
            <= a["retries"]
            <= a["calls"] - a["silent"]
        )
        or bool(a["first_retry"]) != bool(a["retries"])
        or bool(a["first_loss"]) != bool(a["lost_calls"])
        or not 0 <= a["silent_difference"] <= a["max_diff"]
    ):
        raise ValueError("Inconsistent numerical counts")
    return {
        **a,
        "status": rec["status"],
        "seed": rec["seed"],
        "example_hash": rec["example_hash"],
    }


def failures(folder):
    batch = load(folder, "failure", None)
    detail = []
    for k in range(4):
        for job in fit.data.jobs(k):
            path = fit.file(*job)
            data = it.read(path)["runs"]
            q = it.read(old.P / "draws" / path.name)
            if q["release_draws"] != stamp(path):
                raise ValueError("Different original inputs")
            expected = {}
            for name, r in data.items():
                if r["status"] == "completed":
                    continue
                if r["status"] != "LinAlgError":
                    raise ValueError("Unexpected original failure")
                expected[name] = r
                changed = q["changed"][name]
                if r["example_hash"] != changed["example_hash"]:
                    expected[name + " (follow-up)"] = changed
            if not expected:
                continue
            block = batch.pop(path.name)
            if set(block) != set(expected):
                raise ValueError("Incomplete failure list")
            for name, t in expected.items():
                obs = block[name]
                new.same(t, obs)
                changed = q["changed"].get(name)
                if changed and t["example_hash"] == changed["example_hash"]:
                    new.same(changed, obs)
                detail.append(
                    dict(
                        split=path.name,
                        fit=name,
                        interrupted_at=t.get("failed_at"),
                        **monitor_summary(obs, False),
                    )
                )
    if batch or not detail:
        raise ValueError("Incorrect failure inventory")
    return pd.DataFrame(detail)


def replay(inputs, path, recs, strict):
    prior = it.read(path)["runs"]
    fixed = it.read(old.P / "draws" / path.name)
    if fixed["release_draws"] != stamp(path):
        raise ValueError("Wrong training record")
    details = []
    todo = recs.copy()

    def generate(key, a, seed):
        if key.endswith("-" + it.FIXED):
            return it.run_fit(a, seed, prior[key])
        reference = fixed["changed"].get(key, prior[key])
        rec = todo.pop(key)
        new.check_inputs(rec, it.mix.digest(a), seed)
        if not strict:
            new.same(reference, rec)
        m = monitor_summary(rec, strict)
        equal = rec["steps"] == [
            {"raw": s["raw"], "step": s["step"]} for s in reference["steps"]
        ]
        if not strict and not equal:
            raise ValueError("Proposals changed")
        details.append(
            dict(
                slot=key,
                rank=int(np.linalg.matrix_rank(a)),
                unique=len(np.unique(a, axis=0)),
                identical=equal,
                **m,
            )
        )
        if rec["status"] != "completed":
            if not strict or rec["status"] not in ("LinAlgError", "nonfinite"):
                raise ValueError("Unexpected failure")
            return rec, None
        steps = rec["steps"]
        if [q["step"] for q in steps] != [0, 300, 750, 1200]:
            raise ValueError("Missing checkpoint")
        raw = np.array([q["raw"] for q in steps])
        if raw.shape != (4, 24, 16) or not np.isfinite(raw).all():
            raise ValueError("Changed output")
        return rec, raw[-1]

    rules, _, progress = it.optimize(*inputs, generate)
    if todo or len(details) != 8:
        raise ValueError("Missing training runs")
    return rules, pd.DataFrame(details), progress[progress.method.eq(it.PG)]


def receipt():
    files = [
        HERE / s
        for s in [
            "RIDGE_PLAN.md",
            "RIDGE_EXTRA.md",
            "active_release.py",
            "ridge_rank.py",
            "ridge_monitor.py",
            "ridge_train.py",
            "ridge_package.py",
        ]
    ] + [
        HERE.parent / "formulation.active.json",
        old.P / "lock.json",
        ROUND / "round.json",
        ROUND / "picks.json",
    ]
    files += [
        P / s
        for s in [
            "scores.csv.gz",
            "choices.csv.gz",
            "fits.csv.gz",
            "training.csv.gz",
            "weights.csv.gz",
            "previous.csv",
            "changes.csv",
            "membership.csv",
        ]
    ]
    draws = sorted((P / "draws").glob("*.json.gz"))
    if len(draws) != 17:
        raise ValueError("Incomplete replay")
    return {str(f.relative_to(HERE.parents[1])): stamp(f) for f in files + draws}


def verify(t):
    if json.loads((P / "lock.json").read_text()) != receipt():
        raise ValueError("Selection lock changed")
    z = table(P / "scores.csv.gz")
    c, ids = fit.old.select(t, z)
    save(P / "choices.csv.gz", c, True)
    save(ROUND / "picks.json", kept(ids), True)
    return z, c


def kept(ids):
    return {s: ids[s] for s in [ORD, SENS, ORD + SH, SENS + SH, *CHECKS]}


def compare(z, c):
    totals = []
    names = []
    for f in fit.old.FRAC:
        for sh in [False, True] if f == 1 else [False]:
            ref, old_fix, release, experiment = (
                (it.SHUFFLE, old.SHUFFLED, ORD + SH, SENS + SH)
                if sh
                else (it.PG, old.FIX, ORD, SENS)
            )
            for before, after in [
                (ref, release),
                (old_fix, release),
                (release, experiment),
            ]:
                for k in range(4):
                    block = z[z.fraction.eq(f) & z.fold.eq(k)]
                    top = c[c.fraction.eq(f) & c.fold.eq(k)]
                    a, b = [
                        top[top.rule.eq(name)].sort_values("position").id.to_list()
                        for name in (before, after)
                    ]
                    x, y = [
                        block.sort_values(
                            [name, "key"], ascending=[False, True]
                        ).id.to_numpy()
                        for name in (before, after)
                    ]
                    if len(a) != 5 or a != x[:5].tolist() or b != y[:5].tolist():
                        raise ValueError("Changed order")
                    info = {
                        "fraction": f,
                        "fold": k,
                        "shuffled": sh,
                        "before": before,
                        "after": after,
                    }
                    delta = (block[before] - block[after]).abs()
                    totals.append(
                        dict(
                            **info,
                            n=len(block),
                            changed_scores=int(delta.ne(0).sum()),
                            max_change=delta.max(),
                            changed_positions=int((x != y).sum()),
                            overlap=len(set(a) & set(b)),
                            identical_slots=int((x[:5] == y[:5]).sum()),
                        )
                    )
                    for q in sorted(set(a) | set(b)):
                        i, j = [
                            lst.index(q) + 1 if q in lst else None for lst in [a, b]
                        ]
                        if i != j:
                            names.append(dict(**info, id=q, was=i, now=j))
    return pd.DataFrame(totals), pd.DataFrame(
        names,
        columns=["fraction", "fold", "shuffled", "before", "after", "id", "was", "now"],
    )


def run(check):
    source = fit.data.frozen()
    t = source[0]
    z, c = old.verify(t, fit.old)
    prev = z.copy()
    folder = P / "draws"
    detail = failures(folder)
    counts = []
    progress = []
    weights = []
    for job, inputs, held, te in new.study_inputs(fit, source):
        k, f, sh = job
        path = fit.file(*job)
        extra = "extra-" if f != 1 or sh else ""
        block = z[z.fraction.eq(f) & z.fold.eq(k)].set_index(
            "key", drop=False, verify_integrity=True
        )
        if not np.array_equal(block.key, t.key.iloc[te]):
            raise ValueError("Different held-out keys")
        for part, title in MODES.items():
            records = load(folder, extra + part, k)[path.name]
            rules, d, training = replay(inputs, path, records, part == "sensitive")
            col = title + (SH if sh else "")
            info = {"rule": col, "fold": k, "fraction": f, "shuffled": sh}
            counts.append(d.assign(**info))
            progress.append(training.assign(**info))
            weights.extend(
                dict(**info, feature=a, weight=b)
                for a, b in zip(fit.data.FEATURES, rules[it.PG], strict=True)
            )
            pred = held @ rules[it.PG]
            if part == "ordinary" and not np.array_equal(
                block[old.SHUFFLED if sh else old.FIX], pred
            ):
                raise ValueError("Held scores changed")
            z.loc[z.fraction.eq(f) & z.fold.eq(k), col] = pred
        print(path.name, flush=True)
    if not z[prev.columns].equals(prev):
        raise ValueError("Original scores changed")
    for name in MODES.values():
        if z[name].isna().any() or not z[name + SH].notna().equals(z.fraction.eq(1)):
            raise ValueError("Incomplete scores")
    choices, ids = fit.old.select(t, z)
    if not choices[choices.rule.isin(prev.columns)].reset_index(drop=True).equals(c):
        raise ValueError("Original selection changed")
    stats, names = compare(z, choices)
    meta = {
        "title": "Does ParticleGAN 0.19.1 change which compounds we would test?",
        "source": "research/treatment/current_v17/RIDGE_PLAN.md",
        "design": "We repeated the same four-round search and varied when the calculation switched precision. Shuffled controls break the training association. The same measurements are reused.",
        "endpoint": fit.old.ENDPOINT + ".",
    }
    for path, data in [
        (P / "scores.csv.gz", z),
        (P / "choices.csv.gz", choices),
        (P / "fits.csv.gz", pd.concat(counts, ignore_index=True)),
        (P / "training.csv.gz", pd.concat(progress, ignore_index=True)),
        (P / "weights.csv.gz", pd.DataFrame(weights)),
        (P / "previous.csv", detail),
        (P / "changes.csv", stats),
        (P / "membership.csv", names),
        (ROUND / "round.json", meta),
        (ROUND / "picks.json", kept(ids)),
    ]:
        save(path, data, check)
    save(P / "lock.json", receipt(), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
