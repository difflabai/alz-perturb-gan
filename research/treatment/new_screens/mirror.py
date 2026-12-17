"""Independently hash every U-2 OS sample in the Zenodo mirror. Run in the rdata environment."""

import csv
import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np
import rdata


def strings(vector):
    return [x.value.decode() for x in vector.value]


def main(root):
    for name in ("Sample_key", "Chemical_dictionary"):
        rdata.read_rds(root / f"{name}.rds").to_csv(
            root / f"{name}.csv.gz", index=False
        )
    data = rdata.parser.parse_file(root / "Probe_counts.rds").object
    assert data.attributes.tag.value.value == b"names"
    columns = strings(data.attributes.value[0])
    probes = strings(data.value[0])
    print(len(columns), columns[:3], len(probes), probes[:3], flush=True)
    assert len(columns) == len(set(columns)) == 32887
    assert len(probes) == len(set(probes)) == 22537
    idx = np.argsort(probes)
    phash = hashlib.sha256("\n".join(sorted(probes)).encode()).hexdigest()
    with (root / "mirror.csv").open("w") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(("code", "probes_sha256", "counts_sha256"))
        for i in range(1, len(columns), 128):
            values = np.stack([col.value for col in data.value[i : i + 128]])
            assert values.shape[1] == len(idx)
            rows = np.ascontiguousarray(values[:, idx], dtype="<i4")
            assert rows.min() >= 0 and np.array_equal(rows, values[:, idx])
            for code, row in zip(columns[i : i + 128], rows, strict=True):
                w.writerow([code, phash, hashlib.sha256(row).hexdigest()])


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        main(Path(sys.argv[1]))
