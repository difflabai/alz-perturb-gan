"""Parallel ranged download of the bytes of a file not yet on disk.

Usage: python parallel_download.py URL OUT TOTAL_BYTES [NPARTS]

Parts land as <OUT>.partNN and are appended to OUT in order once every
part has exactly the expected size. Each request's bytes are kept only
when the final response is 206 with a Content-Range that starts at the
requested offset and names TOTAL_BYTES as the object size; an HTTP error
(curl --fail), a 200 that ignores Range, or a wrong range is discarded.
--max-filesize caps each request at the bytes still wanted, so a server
that ignores Range is cut off at the Content-Length check rather than
streaming the whole object into every part.

There is no wall-clock limit. curl aborts a stalled transfer (below
10 kB/s for 5 min) and the part resumes from the bytes it already holds,
so slow but steady connections finish. A part gives up after `attempts`
consecutive requests that add no bytes. Rerunning resumes: finished and
partial parts are kept, OUT's existing prefix is kept. <OUT>.plan records
the original part layout through both fetching and assembly. Assembly syncs
each appended part before removing it. A rerun skips assembled ranges
and rewrites a partially appended range from its part. With no plan, an
OUT of TOTAL_BYTES is already complete by the same size check as assembly.

For GSE342635_HypoAD.h5ad, TOTAL_BYTES is 51,107,823,722; write OUT to a
gitignored directory with more than 60 GB free (parts plus the assembled file).
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CURL = ["curl", "--fail", "--silent", "--show-error", "--location",
        "--retry", "5", "--retry-delay", "5", "--retry-connrefused",
        "--connect-timeout", "60", "--speed-limit", "10000", "--speed-time", "300"]


def plan(have: int, total: int, nparts: int) -> list[tuple[int, int, int]]:
    if nparts <= 0 or not 0 <= have < total:
        raise ValueError(f"invalid part layout: {have} of {total} bytes, {nparts} parts")
    part = (total - have + nparts - 1) // nparts
    jobs = []
    for k in range(nparts):
        lo = have + k * part
        hi = min(total - 1, lo + part - 1)
        if lo > hi:
            break
        jobs.append((k, lo, hi))
    return jobs


def _size(path: str) -> int:
    return os.path.getsize(path) if os.path.exists(path) else 0


def _remove(*paths: str) -> None:
    for path in paths:
        if os.path.exists(path):
            os.remove(path)


def final_response(header_file: str) -> tuple[int | None, str | None]:
    """Status and Content-Range of the last response in a curl -D dump."""
    status, crange = None, None
    if not os.path.exists(header_file):
        return status, crange
    with open(header_file, "rb") as fh:
        for line in fh.read().decode("latin-1").splitlines():
            if line.startswith("HTTP/"):
                parts = line.split()
                status = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
                crange = None
            elif line.lower().startswith("content-range:"):
                crange = line.split(":", 1)[1].strip()
    return status, crange


def range_ok(status, crange, start: int, last: int, received: int, total: int | None) -> bool:
    if status != 206 or not crange:
        return False
    m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", crange)
    if not m or int(m.group(1)) != start:
        return False
    end = int(m.group(2))
    return start <= end <= last and 0 < received <= end - start + 1 and (
        total is None or m.group(3) == str(total))


def fetch(url: str, out: str, job, attempts: int = 3, curl=CURL,
          total: int | None = None) -> tuple[int, bool]:
    k, lo, hi = job
    p = f"{out}.part{k:02d}"
    chunk, hdr = f"{p}.chunk", f"{p}.hdr"
    want = hi - lo + 1
    stalls = 0
    while True:
        have = _size(p)
        if have > want:
            _remove(p)
            have = 0
        if have == want:
            _remove(chunk, hdr)
            return k, True
        if stalls >= attempts:
            _remove(chunk, hdr)
            return k, False
        start = lo + have
        _remove(chunk, hdr)
        rc = subprocess.run(
            [*curl, "--max-filesize", str(hi - start + 1), "-D", hdr,
             "-r", f"{start}-{hi}", "-o", chunk, url], check=False).returncode
        status, crange = final_response(hdr)
        got = _size(chunk)
        if range_ok(status, crange, start, hi, got, total):
            with open(p, "ab") as fout, open(chunk, "rb") as fin:
                shutil.copyfileobj(fin, fout, 8 * 1024 * 1024)
            stalls = 0
        else:
            got = 0
            stalls += 1
        if have + got != want:
            print(f"part {k:02d}: curl rc={rc} status={status} range={crange!r} "
                  f"kept={got} have={have + got} want={want}", file=sys.stderr, flush=True)


def assemble(out: str, jobs) -> None:
    """The output length marks the assembled prefix in the original layout."""
    with open(out, "ab") as fout:
        for k, lo, hi in jobs:
            part = f"{out}.part{k:02d}"
            if fout.tell() <= hi:
                # A crash mid-copy can leave any prefix of this part in OUT.
                # The complete part is kept until its replacement is durable.
                fout.truncate(lo)
                fout.seek(lo)
                with open(part, "rb") as fin:
                    shutil.copyfileobj(fin, fout, 8 * 1024 * 1024)
                fout.flush()
                os.fsync(fout.fileno())
            _remove(part)


def download(url: str, out: str, total: int, nparts: int, curl, workers: int) -> int:
    have = _size(out)
    plan_file = Path(f"{out}.plan")
    if total <= 0 or nparts <= 0 or have > total:
        raise ValueError(f"invalid size or part count: {have} of {total} bytes, {nparts} parts")

    if plan_file.exists():
        layout = json.loads(plan_file.read_text())
        # Old plans store the original OUT length as the first range's start.
        ranges = layout.get("jobs") if isinstance(layout, dict) else None
        if (not isinstance(ranges, list) or not ranges or not isinstance(ranges[0], list)
                or len(ranges[0]) != 3 or type(ranges[0][1]) is not int):
            raise ValueError(f"{plan_file} has no valid part layout")
        start = ranges[0][1]
        jobs = plan(start, total, nparts)
        if layout != {"url": url, "total": total, "jobs": [list(j) for j in jobs]}:
            raise ValueError(f"{plan_file} records a different part layout")
        if have < start:
            raise ValueError(f"{out} is missing the original {start}-byte prefix")
    else:
        target = Path(out)
        part_name = re.compile(re.escape(target.name) + r"\.part\d+(?:\.(?:chunk|hdr))?")
        if any(part_name.fullmatch(p.name) for p in target.parent.iterdir()):
            raise ValueError(f"cannot resume part files without their {plan_file}")
        if have == total:
            print("assembled size:", have, "expected:", total, flush=True)
            return 0
        jobs = plan(have, total, nparts)
        layout = {"url": url, "total": total, "jobs": [list(j) for j in jobs]}
        pending_plan = Path(f"{plan_file}.tmp")
        pending_plan.write_text(json.dumps(layout))
        pending_plan.replace(plan_file)

    remaining = [job for job in jobs if job[2] >= have]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(lambda j: fetch(url, out, j, curl=curl, total=total), remaining))
    print("results:", results, flush=True)
    if not all(ok for _, ok in results):
        print("INCOMPLETE", flush=True)
        return 1
    assemble(out, jobs)
    size = os.path.getsize(out)
    print("assembled size:", size, "expected:", total, flush=True)
    if size != total:
        return 1
    _remove(plan_file)
    return 0


def main(argv=None, curl=CURL, workers: int = 8) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) not in (3, 4):
        print("usage: parallel_download.py URL OUT TOTAL_BYTES [NPARTS]", file=sys.stderr)
        return 2
    url, out = argv[:2]
    target = Path(out)
    try:
        total = int(argv[2])
        nparts = int(argv[3]) if len(argv) == 4 else 16
        # All part names and the plan belong to this output. Keep the lock's
        # inode across retries so another invocation cannot race assembly.
        with target.with_name(f".{target.name}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return download(url, out, total, nparts, curl, workers)
    except BlockingIOError:
        print(f"another download holds {out}", file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        print(f"download failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
