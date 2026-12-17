"""Read four public count series into a local scratch folder. No outcomes computed."""

import argparse
import csv
import gzip
import hashlib
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SITES = {"274318": "U2", "284321": "HEP", "272548": "MCF", "296254": "T"}
SIZES = {"U2": 32886, "HEP": 32886, "MCF": 46062, "T": 8598}


def download(root):
    root.mkdir(exist_ok=True, parents=True)
    for entry in (HERE / "ARCHIVES.sha256").read_text().splitlines():
        sha, name = entry.split()
        out = root / name
        if not out.exists():
            if name.startswith("GSE"):
                code = name[:9]
                url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{code[:6]}nnn/{code}/suppl/{name}"
            else:
                url = f"https://zenodo.org/api/records/15084943/files/{name}/content"
            tmp = out.with_suffix(".tmp")
            with urlopen(url, timeout=240) as resp, tmp.open("wb") as f:
                copyfileobj(resp, f)
            tmp.replace(out)
        with out.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(name)


def read_counts(path):
    site = SITES[path.name[3:9]]
    t = site == "T"
    delim = "\t" if t else ","
    fields = 3 if t else 1
    genes = pd.read_csv(
        HERE.parent / "repurpose/contrasts.csv.gz", keep_default_na=False
    ).gene
    landmark = {g: i for i, g in enumerate(genes)}
    assert len(landmark) == len(genes) == 978
    probes = []
    seen = np.zeros(len(genes), int)
    with gzip.open(path, "rt") as f:
        headers = next(csv.reader([next(f)], delimiter=delim))
        assert headers[:fields] == (
            ["entrez_id", "probe_id", "gene"] if t else ["probe_id"]
        )
        codes = headers[fields:]
        n = len(codes)
        assert (
            n
            == len(set(codes))
            == (
                8598
                if t
                else 702
                if path.name == "GSE272548_mcf7_pg3_count_data.csv.gz"
                else 1134
            )
        )
        total = np.zeros(n, np.int64)
        covered = np.zeros(n, int)
        small = np.zeros((len(genes), n), np.int64)
        if site == "U2":
            original = np.empty((22537, n), np.int32)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for j, row in enumerate(f):
                *desc, values = row.split(delim, fields)
                probe = desc[1 if t else 0].strip('"')
                gene = desc[2] if t else probe.rsplit("_", 1)[0]
                probes.append(probe)
                a = np.fromstring(values, sep=delim, dtype=np.int32)
                assert a.shape == (n,) and a.min() >= 0
                if site == "U2":
                    original[j, :] = a
                total += a
                covered += a >= 5
                if gene in landmark:
                    k = landmark[gene]
                    seen[k] += 1
                    small[k] += a
    assert len(probes) == len(set(probes))
    assert (seen > 0).sum() >= 800
    assert (small.sum(axis=0) <= total).all()
    if site == "U2":
        sha = hashlib.sha256("\n".join(sorted(probes)).encode()).hexdigest()
        assert len(probes) == len(original)
        order = np.argsort(probes)
        raw = np.ascontiguousarray(original[order, :].T, dtype="<i4")
        mirror = pd.read_csv(path.parent / "mirror.csv").set_index("code").loc[codes]
        assert mirror.probes_sha256.eq(sha).all()
        for code, x, ref in zip(codes, raw, mirror.counts_sha256, strict=True):
            if hashlib.sha256(x).hexdigest() != ref:
                raise ValueError(f"mirror mismatch {code}")
    return site, codes, total, covered, small.T, seen, len(probes)


def extract(root, workers):
    paths = sorted(root.glob("GSE*gz"))
    assert len(paths) == 100
    for num, site in SITES.items():
        files = [x for x in paths if x.name.startswith(f"GSE{num}_")]
        with ProcessPoolExecutor(workers) as pool:
            columns = list(pool.map(read_counts, files))
        _, codes, total, covered, small, seen, nprobe = zip(*columns, strict=True)
        assert len(set(nprobe)) == 1 and np.all(np.array(seen) == seen[0])
        codes = np.concatenate(codes)
        assert len(codes) == len(set(codes)) == SIZES[site]
        print(site, len(codes), nprobe[0], sum(seen[0] > 0), flush=True)
        np.savez(
            root / (site + ".npz"),
            codes=codes,
            total=np.concatenate(total),
            covered=np.concatenate(covered),
            small=np.concatenate(small),
            seen=seen[0],
            nprobe=nprobe[0],
        )
        del columns, small


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    if args.fetch:
        download(args.root)
    else:
        extract(args.root, args.workers)
