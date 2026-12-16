"""Acquire public published human-cell transcriptome summary matrices."""

import argparse
import concurrent.futures
import hashlib
import os
import threading
import time
from pathlib import Path

import requests

RELEASE = "https://lincs-dcic.s3.amazonaws.com/LINCS-sigs-2021/gctx/cd-coefficient/"
ARCHIVE = {
    "shRNA": (7869050200, "d0609b2b55816202da9d8107ba8e06de-1501"),
    "oe": (1691612568, "59ce19b504bf3eb1d4421dfed6b177d7-323"),
    "xpr": (7016682296, "da5df620138caed2f83c7ff0e27e96c5-1339"),
}
CHUNK = 5 * 1024 * 1024


def file_for(base, kind):
    return base / (kind + "_coeff_mat.gctx")


def checksum(file, size):
    parts = []
    with file.open("rb") as fp:
        while data := fp.read(CHUNK):
            parts.append(hashlib.md5(data).digest())
    if file.stat().st_size != size:
        raise ValueError("file length")
    return hashlib.md5(b"".join(parts)).hexdigest() + "-" + str(len(parts))


def fetch(base, kind, workers):
    expected, tag = ARCHIVE[kind]
    path = file_for(base, kind)
    url = RELEASE + path.name
    if path.exists():
        if checksum(path, expected) != tag:
            raise ValueError("checksum failed")
        print("verified", kind)
        return
    temp = path.with_suffix(".part")
    status = path.with_suffix(".status")
    status.mkdir(parents=True, exist_ok=True)
    chunks = (expected + CHUNK - 1) // CHUNK
    ctx = threading.local()

    def receive(i):
        start = i * CHUNK
        stop = min(expected, start + CHUNK)
        mark = status / str(i)
        if (
            mark.exists()
            and hashlib.md5(os.pread(fd, stop - start, start)).hexdigest()
            == mark.read_text()
        ):
            return
        if not hasattr(ctx, "session"):
            ctx.session = requests.Session()
        for tries in range(6):
            try:
                r = ctx.session.get(
                    url,
                    headers={
                        "Range": f"bytes={start}-{stop - 1}",
                        "If-Match": '"' + tag + '"',
                    },
                    timeout=(10, 60),
                )
                r.raise_for_status()
                if (
                    r.status_code != 206
                    or r.headers["Content-Range"]
                    != f"bytes {start}-{stop - 1}/{expected}"
                    or r.headers["ETag"].strip('"') != tag
                    or len(r.content) != stop - start
                ):
                    raise ValueError("different release")
                if os.pwrite(fd, r.content, start) != len(r.content):
                    raise ValueError("short write")
                mark.write_text(hashlib.md5(r.content).hexdigest())
                return
            except (requests.RequestException, ValueError):
                if tries == 5:
                    raise
                time.sleep(2**tries)

    fd = os.open(str(temp), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        os.ftruncate(fd, expected)
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            for i, _ in enumerate(pool.map(receive, range(chunks - 1, -1, -1)), 1):
                if i % 120 == 0 or i == 1 or i == chunks:
                    print(kind, i, chunks, flush=True)
        os.fsync(fd)
    finally:
        os.close(fd)
    if checksum(temp, expected) != tag:
        raise ValueError("bad archive")
    temp.replace(path)
    print("verified", kind, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--only", choices=list(ARCHIVE))
    a = p.parse_args()
    a.directory.mkdir(parents=True, exist_ok=True)
    for k in [a.only] if a.only else ARCHIVE:
        fetch(a.directory, k, a.workers)
