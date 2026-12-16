"""Subset the public CID-InChI-Key dump before checking chemical structures."""

import argparse

try:
    from isal import igzip as gzip
except ImportError:
    import gzip
import hashlib
from pathlib import Path

MD5 = "38a978d9cb2cb7f9458524a21380d522"


def keep(table, cache, check=True):
    wanted = set((cache / "cids").read_bytes().split())
    out = cache / "sample.tsv"
    tmp = out.with_suffix(".tmp")
    if check:
        with table.open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() != MD5:
                raise ValueError("different December 2026 compound snapshot")
    with gzip.open(table, "rb") as f, tmp.open("wb") as dest:
        for line in f:
            key = line[: line.index(b"\t")]
            if key in wanted:
                dest.write(line)
                wanted.remove(key)
    tmp.replace(out)
    (cache / "unresolved").write_bytes(b"".join(v + b"\n" for v in sorted(wanted)))
    print(len(wanted), "missing CIDs")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("table", type=Path)
    p.add_argument("cache", type=Path)
    a = p.parse_args()
    keep(a.table, a.cache)
