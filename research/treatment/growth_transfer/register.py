"""Register exact per-drug tests before joining measured outcomes."""

import argparse
import csv
import json
from pathlib import Path

from locked import digest, testid, verify_inputs

ROUNDS = {"NCI and CTRP": "2026-12-16-growth", "Sanger": "2026-12-16-sanger"}


def save(path, v, check):
    content = json.dumps(v, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if check:
        if path.read_text() != content:
            raise ValueError("Outdated " + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


def files():
    paths = [
        "locked.py",
        "register.py",
        "decide.py",
        "model.py",
        "assemble.py",
        "sanger.py",
        "diagnose.py",
        "recover_nci.py",
        "families.py",
        "TRAINING.sha256",
        "folds.csv",
        "picks.csv",
        "diagnostic.json",
        "PLAN.md",
        "MODELS.md",
        "NUMERICS.md",
    ]
    for n in (25, 50, 75, 100):
        paths.extend(
            [f"weights_{n}.csv", f"components_{n}.csv.gz", f"predictions_{n}.csv.gz"]
        )
        for seed in [22, 251]:
            paths.extend([f"run_{n}_{seed}.json", f"proposals_{n}_{seed}.csv.gz"])
    return paths


def register(check):
    verify_inputs()
    with Path("picks.csv").open() as f:
        picks = list(csv.DictReader(f))
    releases = {
        json.loads(Path(f).read_text()).get("release", "0.18.1")
        for f in files()
        if f.startswith("run_")
    }
    if len(releases) != 1 or not releases <= {"0.18.1", "0.19.0"}:
        raise ValueError("Mixed or unknown training releases")
    info = {
        "date": "2026-12-16",
        "recipe": "unified_v17",
        "release": releases.pop(),
        "budget": 10,
        "development": {"compounds": 155, "families": 152, "observations": 991},
        "test": {
            "NCI and CTRP": {"drugs": 104, "observations": 912},
            "Sanger": {"drugs": 34, "observations": 192},
        },
        "hashes": {f: digest(f) for f in files()},
    }
    for test, round_id in ROUNDS.items():
        mapping = {}
        for r in picks:
            if r["test"] == test:
                block = mapping.setdefault(r["method"], [])
                if len(block) + 1 != int(r["rank"]):
                    raise ValueError("Picks out of order")
                block.append(testid(r))
        for v in mapping.values():
            if len(v) != 10 or len({i.split("|")[0] for i in v}) != 10:
                raise ValueError("Replicated drug")
        if len(mapping) < 35:
            raise ValueError("Missing comparisons")
        root = Path("../../rounds") / round_id
        meta = {
            "title": "Can we spot growth warnings in another lab? " + test,
            "endpoint": "A hit means the other lab’s median signal was below 80% of control when the preferred PRISM run was at least 80%. A high count finds problems, not treatments.",
            "design": "Each list names ten of "
            + str(info["test"][test]["drugs"])
            + " held medicines, one level each. These same cross-project results appear in all three reports. The reordered run is a diagnostic.",
            "source": "research/treatment/growth_transfer/PLAN.md",
        }
        save(root / "picks.json", mapping, check)
        save(root / "round.json", meta, check)
        for k in ("round.json", "picks.json"):
            info["hashes"][str(root / k)] = digest(root / k)
    save(Path("freeze.json"), info, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    register(p.parse_args().check)
