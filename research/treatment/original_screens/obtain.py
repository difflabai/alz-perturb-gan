"""Fetch named public assay files with HTTP ranges and ZIP CRC validation."""

import argparse
import gzip
import json
import tempfile
import time
import zipfile
from pathlib import Path

import requests

PANEL = {
    "copd": [720511, 743267, 743402, 1224863, 1224864],
    "osteo": [588674, 624132, 624133, 624134, 743417, 720490, 720724, 743415, 588342],
    "alz": [1468, 1460, 1463, 1285, 1006, 1276],
}
BASE = Path(__file__).resolve().parent
STUDY = json.loads((BASE.parent / "repurpose/freeze.json").read_text())["study"]


def ranges(link, start, stop=None):
    spec = f"bytes={start}" if stop is None else f"bytes={start}-{stop - 1}"
    for j in range(5):
        try:
            r = requests.get(link, headers={"Range": spec}, timeout=(8, 60))
            r.raise_for_status()
            size = int(r.headers["Content-Range"].split("/")[-1])
            low, high = (size + start, size) if stop is None else (start, stop)
            if (
                r.status_code != 206
                or r.headers["Content-Range"] != f"bytes {low}-{high - 1}/{size}"
                or len(r.content) != high - low
            ):
                raise ValueError("range unsupported")
            return size, r.content
        except (ValueError, KeyError, requests.RequestException):
            if j == 4:
                raise
            time.sleep(1.4**j)
    raise ValueError("unreachable")


def collect(folder, ids):
    folder.mkdir(parents=True, exist_ok=True)
    work = {}
    for aid in ids:
        if (folder / f"{aid}.csv.gz").exists():
            continue
        first = 1000 * ((aid - 1) // 1000) + 1
        work.setdefault(f"{first:07d}_{first + 999:07d}", []).append(aid)
    for stem, subset in work.items():
        link = f"https://ftp.ncbi.nlm.nih.gov/pubchem/Bioassay/CSV/Data/{stem}.zip"
        size, tail = ranges(link, -200000)
        with tempfile.TemporaryFile() as file:
            file.seek(size - len(tail))
            file.write(tail)
            with zipfile.ZipFile(file) as z:
                for aid in subset:
                    member = z.getinfo(f"{stem}/{aid}.csv.gz")
                    offset = member.header_offset
                    end = min(size, offset + member.compress_size + 1024)
                    step = 10 * 1024**2
                    for pos in range(offset, end, step):
                        n, data = ranges(link, pos, min(end, pos + step))
                        if n != size:
                            raise ValueError("archive updated during download")
                        file.seek(pos)
                        file.write(data)
                    raw = z.read(member)
                    path = folder / f"{aid}.csv.gz"
                    if not raw.startswith(b"\x1f\x8b"):
                        raise ValueError("unexpected CSV encoding")
                    tmp = path.with_suffix(".part")
                    tmp.write_bytes(raw)
                    with gzip.open(tmp, "rb") as fp:
                        while fp.read(1024 * 1024):
                            pass
                    tmp.replace(path)
                    print(aid, len(raw), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    ids = [v for sub in PANEL.values() for v in sub] if args.all else PANEL[STUDY]
    collect(args.folder, ids)
