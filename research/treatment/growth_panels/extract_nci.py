"""Recover NCI chemical identities and raw data using only exact parent matches."""

import argparse
import csv
import hashlib
import os
import subprocess
import sys
from pathlib import Path

from rdkit import rdBase

LUNG = Path(os.environ["LUNG"]) / "research/treatment"
sys.path.insert(0, str(LUNG / "lincs"))
import catalogue

DIGESTS = {
    "nsc_smiles.csv": "1e5cb58713d0a22b8cbb8865687d357bce3bda2caa2b1b0a2e7b20c58ddd75d3",
    "HTS384_DOSERESP.csv": "4088c00b6eea513c4d5add4e7052b53f66a13c4c541c42ef853f8658a9db8cba",
    "DOSERESP.zip": "3b95b7d846f37eaafa18a167118f8ec803d3f1eab5bba2631b9abe3503bd122c",
}


def sha(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def extract(folder):
    for f, h in DIGESTS.items():
        if sha(folder / f) != h:
            raise ValueError(f)
    keep = {}
    for name in ("LUNG", "BONE", "NEURON"):
        with (
            Path(os.environ[name]) / "research/treatment/extended/enrolled.csv"
        ).open() as f:
            for r in csv.DictReader(f):
                if r["group"] not in ("original", "added"):
                    continue
                if keep.setdefault(r["inchikey"], r["key"]) != r["key"]:
                    raise ValueError("Ambiguous key")
    print(len(keep), "distinct medicines", flush=True)
    nscs = set()
    seen = set()
    failures = 0
    with (
        rdBase.BlockLogs(),
        (folder / "nsc_smiles.csv").open() as f,
        (folder / "matched.csv").open("w") as out,
    ):
        dst = csv.writer(out, lineterminator="\n")
        dst.writerow(["NSC", "key", "inchikey", "smiles"])
        for r in csv.DictReader(f):
            n, s = r["NSC"], r["SMILES"]
            if n in seen:
                raise ValueError("Duplicate NSC")
            seen.add(n)
            try:
                k = catalogue.parent_key(s) if s else ""
            except (RuntimeError, ValueError):
                k = ""
            if not k:
                failures += 1
            if k in keep:
                dst.writerow([n, keep[k], k, s])
                nscs.add(n)
    print(
        "Archive", len(seen), "unresolved", failures, "matched", len(nscs), flush=True
    )

    def subset(f, file, idx):
        # Numeric identifiers before quoted free text. Retain raw CSV for exact replay.
        ids = {v.encode("ascii") for v in nscs}
        nobs = 0
        nall = 0
        with (folder / file).open("wb") as out:
            head = next(f)
            assert head.split(b",")[idx] == b"NSC"
            out.write(head)
            for line in f:
                nall += 1
                if line.split(b",", idx + 1)[idx] in ids:
                    out.write(line)
                    nobs += 1
        print(file, nobs, nall, flush=True)

    with (folder / "HTS384_DOSERESP.csv").open("rb") as f:
        subset(f, "new.csv", 2)
    # Deflate64 needs an external decoder.
    with subprocess.Popen(
        ["unzip", "-p", folder / "DOSERESP.zip", "DOSERESP.csv"], stdout=subprocess.PIPE
    ) as proc:
        subset(proc.stdout, "old.csv", 3)
        if proc.wait() != 0:
            raise RuntimeError("NCI extract failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    extract(p.parse_args().folder)
