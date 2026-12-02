"""Extract two checksum-pinned assay tables and an exact-name PubChem identity snapshot."""

import argparse
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from market_registry import resolver
from openpyxl import load_workbook

OUT = Path(__file__).with_name("amyloid")
DIGESTS = (
    "fd53487fc2b2a74a913adcd93f21787c543a12029461589eeebeb8a988191a5f",
    "34c3c2950c85e3f76214625ca7afa08f405c1e3297aade9f87a7953c8702cfb6",
)


def key(value):
    return re.sub(r"\s+", " ", str(value).strip().upper())


def rows(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Source digest changed: {path}")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        return list(book.active.values)[1:]
    finally:
        book.close()


def extract(first, second):
    primary = pd.DataFrame(
        [
            (i, key(r[0]), str(r[1] or ""), r[1] == "-", *r[4:8])
            for i, r in enumerate(rows(first, DIGESTS[0]), start=2)
        ],
        columns=[
            "source_row",
            "screen_name",
            "library_id",
            "vehicle",
            "ab40",
            "ab42",
            "ratio",
            "survival",
        ],
    )
    retest = pd.DataFrame(
        [
            (i, key(r[2]), str(r[5]), *r[10:13])
            for i, r in enumerate(rows(second, DIGESTS[1]), start=2)
            if r[5] is not None
        ],
        columns=["source_row", "screen_name", "library_id", "ab40", "ab42", "ratio"],
    )
    return primary, retest


def main(first, second, cache, output):
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    primary, retest = extract(first, second)
    primary.to_csv(output / "primary.csv", index=False)
    retest.to_csv(output / "retest.csv", index=False)
    # The two component-only retests of a combination cannot establish an effect of that formulation.
    names = set(primary.loc[~primary.vehicle, "screen_name"])
    singles = retest.loc[~retest.library_id.duplicated(keep=False)]
    names.update(singles.screen_name)
    with ThreadPoolExecutor(max_workers=5) as pool:
        identities = list(pool.map(resolver(cache), sorted(names)))
    pd.DataFrame(identities).to_csv(output / "identities.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "second", "cache"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.first, args.second, args.cache, args.output)
