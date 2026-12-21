"""Train the original feedback and control searches on the reconstituted inputs."""

import argparse
import json
from pathlib import Path

import numpy as np

from iteration_scope import local_imports, require_local

with local_imports():
    import prior_fit as bank
    from prior_fit import HERE, JOBS, D, P, it, save, stamp
with local_imports():
    import ridge_rank as original
    from ridge_rank import active
require_local(bank, original, active, original.new, it)


def file(job):
    if job not in JOBS:
        raise ValueError("Unknown job")
    return P / "draws" / (job + ".json.gz")


def train_one(job, inputs, train=False, check=True):
    store = file(job)
    pending = {} if train else it.read(store)["runs"].copy()

    def generate(key, a, seed):
        rec = (
            original.new.retrain(it, a, seed, False, original.PACKAGE)
            if train
            else pending.pop(key)
        )
        original.new.check_inputs(rec, it.mix.digest(a), seed)
        original.monitor_summary(rec, False)
        if train:
            print(D, job, key, rec["status"], rec["monitor"]["retries"], flush=True)
        if rec["status"] != "completed":
            if (
                rec["status"] not in ["LinAlgError", "nonfinite"]
                or not 1 <= rec["failed_at"] <= 1200
            ):
                raise ValueError("Unrecognized fit failure")
            return rec, None
        if [int(a["step"]) for a in rec["steps"]] != [0, 300, 750, 1200]:
            raise ValueError("Wrong update budget")
        v = np.array([s["raw"] for s in rec["steps"]])
        if v.shape != (4, 24, 16) or not np.isfinite(v).all():
            raise ValueError("Invalid proposals")
        return rec, v[-1]

    winner, audit, log = it.optimize(*inputs, generate)
    if (
        pending
        or len(audit["runs"]) != 14
        or set(audit["runs"])
        != {
            str(seed + 10000 * i) + "-" + m
            for seed in it.m.SEEDS
            for m in [it.PG, it.FIXED]
            for i in range(0 if m == it.PG else 1, 4)
        }
    ):
        raise ValueError("Different search budget")
    audit.update(
        study=D,
        job=job,
        wheel=active.WHEEL_SHA256,
        package=original.PACKAGE,
        source=stamp(bank.BANK),
        plan=stamp(bank.roster.PLAN),
        code=stamp(HERE / "prior_search.py"),
    )
    save(store, audit, check or not train)
    return winner, log


def frozen_inputs():
    if json.loads(bank.BANK.read_text()) != bank.receipt():
        raise ValueError("Training inputs changed")
    u, allowed = bank.roster.frozen()
    t = bank.roster.source()
    return u, allowed, t


def run(wheel, only, check):
    active.audit(wheel)
    u, allowed, t = frozen_inputs()
    for job in only or JOBS:
        inputs, z, b = bank.ranking_rows(t, allowed, job)
        if not u.key.equals(b.key) or z.shape != (len(u), 16):
            raise ValueError("Changed candidates")
        train_one(job, inputs, True, check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--only", nargs="+", choices=list(JOBS))
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
