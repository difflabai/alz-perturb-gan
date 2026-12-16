"""Repeat the previous chemical extraction with all available training families."""

import argparse
import csv
import os
import sys
from pathlib import Path

import pandas as pd
from rdkit import rdBase

BASE = Path(os.environ["LUNG"]) / "research/treatment"
sys.path.insert(0, str(BASE / "growth_panels"))
import subprocess

from extract_nci import DIGESTS, catalogue, sha


def roster():
    samples = []
    listed = set()
    for label, env in zip(
        ["copd", "osteo", "alz"], ["LUNG", "BONE", "NEURON"], strict=True
    ):
        root = Path(os.environ[env]) / "research/treatment"
        panel = pd.read_csv(root / "repurpose/universe.csv", keep_default_na=False)
        matrix = pd.read_csv(root / "extended/enrolled.csv", keep_default_na=False)
        ids = matrix[matrix.group.isin(["original", "added"])]
        listed.update(ids.key)
        samples.append(
            panel[["key", "name", "family", "inchikey", "role"]].assign(site=label)
        )
    frame = pd.concat(samples, ignore_index=True)
    if (
        not frame.groupby("key").inchikey.nunique().eq(1).all()
        or not frame.groupby("key").family.nunique().eq(1).all()
    ):
        raise ValueError("Parent/family mismatch")
    q = frame.drop_duplicates("key").copy().sort_values("key")
    q["sites"] = q.key.map(frame.groupby("key").site.agg("|".join))
    if not q.inchikey.is_unique or not set(q.loc[q.role.eq("listed"), "key"]).issubset(
        listed
    ):
        raise ValueError("Roster")
    if set(q.key[q.key.isin(listed)]) != set(q.loc[q.role.eq("listed"), "key"]):
        raise ValueError("Membership mismatch")
    q["role"] = "development"
    q.loc[q.family.isin(q[q.key.isin(listed)].family), "role"] = "related"
    q.loc[q.key.isin(listed), "role"] = "listed"
    return q


def extract(folder):
    for f, h in DIGESTS.items():
        if sha(folder / f) != h:
            raise ValueError(f)
    cohort = roster()
    keep = dict(zip(cohort.inchikey, cohort.key))
    cohort.to_csv(folder / "roster.csv", index=False)
    print(len(keep), "distinct parents", flush=True)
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
