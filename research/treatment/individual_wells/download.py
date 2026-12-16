"""Read only selected public measurements and verify every identifier."""

import argparse
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import requests

from roster import LINCS, REPOS, check, read

ARCHIVES = {
    "instances": (
        "https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/level4/level4_beta_trt_cp_n1805898x12328.gctx",
        89057706488,
        "0b4824716c22f818fbca4ae9f6e04d26-5309",
        1805898,
    ),
    "profiles": (
        "https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/level5/level5_beta_trt_cp_n720216x12328.gctx",
        35518405386,
        "d342ab7f3fa6ece699099bc2d8fc94b8-2118",
        720216,
    ),
    "controls": (
        "https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/level4/level4_beta_ctl_n188708x12328.gctx",
        9306247865,
        "f9c2b9280831e766df540ba37b8fb827-592",
        188708,
    ),
}
OFFSET = 6144
COLS = 12328
WIDTH = 4 * COLS


def segment(data, s, start, stop):
    url, n, tag, _ = ARCHIVES[data]
    for i in range(5):
        try:
            response = s.get(
                url,
                headers={"Range": f"bytes={start}-{stop - 1}", "If-Match": f'"{tag}"'},
                timeout=(15, 65),
            )
            response.raise_for_status()
            if (
                response.status_code != 206
                or response.headers.get("ETag") != f'"{tag}"'
                or response.headers.get("Content-Range")
                != f"bytes {start}-{stop - 1}/{n}"
                or len(response.content) != stop - start
            ):
                raise ValueError("Wrong data range")
            return response.content
        except requests.RequestException:
            if i == 4:
                raise
            time.sleep(2**i)


def metadata(cache, data):
    _, size, _, count = ARCHIVES[data]
    index = cache / (data + "-names.npz")
    if not index.exists():
        tmp = cache / (data + "-sparse.h5")
        try:
            with requests.Session() as client, tmp.open("wb") as f:
                f.write(segment(data, client, 0, OFFSET))
                first = OFFSET + count * WIDTH
                f.seek(first)
                for i in range(first, size, 8388608):
                    f.write(segment(data, client, i, min(i + 8388608, size)))
            with h5py.File(tmp) as f:
                m = f["0/DATA/0/matrix"]
                if (
                    m.id.get_offset() != OFFSET
                    or m.dtype != np.dtype("<f4")
                    or m.shape != (count, COLS)
                    or m.chunks is not None
                ):
                    raise ValueError("Unexpected archive structure")
                ids = f["0/META/COL/id"][:].ravel()
                genes = f["0/META/ROW/id"][:].ravel()
                if (
                    len(ids) != count
                    or len(genes) != COLS
                    or len(set(ids)) != len(ids)
                    or len(set(genes)) != COLS
                ):
                    raise ValueError("Changed identifiers")
                np.savez(index, ids=ids, genes=genes)
        finally:
            tmp.unlink(missing_ok=True)
    with np.load(index, allow_pickle=False) as z:
        return z["ids"], z["genes"]


INDEX = {
    "instances": (
        "9a050ad505ec8cfa3ce2e2be2449b1b3696d22e57b89610d5b02a225d8f17849",
        "08c7adb35fe1917e43f5f41b39027169f2a637bb1579f7286aa255b042867a93",
    ),
    "profiles": (
        "56ef8ef0cd8144c7b061c3ba543f1cc955bacd88b82436fa3722425bea6bef57",
        "08c7adb35fe1917e43f5f41b39027169f2a637bb1579f7286aa255b042867a93",
    ),
    "controls": (
        "add163d7714037ce645358a4ad254fa293551be69b15ed009c74e2e921675a8a",
        "57b3e16832df02e85195815d26c74d8322a0fe284b934e3831eb9170a696d9f1",
    ),
}


def sha(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def extract(cache, data, wanted, symbols, gene_ids, workers):
    ids, cols = metadata(cache, data)
    if (sha(ids), sha(cols)) != INDEX[data]:
        raise ValueError("Archive index changed")
    ix = pd.Index(ids).get_indexer([s.encode() for s in wanted])
    use = pd.Index(cols).get_indexer([s.encode() for s in gene_ids])
    if ix.min() < 0 or use.min() < 0 or len(use) != 978 or len(set(ix)) != len(ix):
        raise ValueError("Missing entry")
    order = np.argsort(ix)
    z = ix[order]
    pieces = np.split(
        order, np.flatnonzero((np.diff(z) > 17) | (z[1:] // 192 != z[:-1] // 192)) + 1
    )
    X = np.empty((len(ix), len(use)), np.float32)
    store = cache / (data + "-partial")
    store.mkdir(exist_ok=True)
    clients = threading.local()

    def recover(o):
        lo, hi = ix[o[0]], ix[o[-1]] + 1
        part = store / f"{lo}_{hi}.npy"
        stamp = hashlib.sha256(ix[o].tobytes() + use.tobytes()).hexdigest()
        note = part.with_suffix(".txt")
        if part.exists() and note.exists():
            try:
                batch = np.load(part, allow_pickle=False)
                if note.read_text() == stamp + " " + sha(batch) and batch.shape == (
                    len(o),
                    len(use),
                ):
                    X[o, :] = batch
                    return
            except (OSError, ValueError):
                pass
        if not hasattr(clients, "http"):
            clients.http = requests.Session()
        chunk = segment(data, clients.http, OFFSET + lo * WIDTH, OFFSET + hi * WIDTH)
        v = np.frombuffer(chunk, dtype="<f4").reshape(-1, COLS)
        batch = v[np.ix_(ix[o] - lo, use)]
        np.save(part, batch)
        note.write_text(stamp + " " + sha(batch))
        X[o, :] = batch

    start = time.monotonic()
    print(data, len(wanted), len(pieces), flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(recover, pieces), 1):
            if i % 200 == 0:
                print(i, len(pieces), round(time.monotonic() - start, 1), flush=True)
    print(
        data,
        X.shape,
        sha(X),
        int((~np.isfinite(X).all(axis=1)).sum()),
        int((X == -666).any(axis=1).sum()),
        flush=True,
    )
    np.savez(
        cache / (data + ".npz"), values=X, genes=np.array(symbols), ids=np.array(wanted)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--only", choices=list(ARCHIVES))
    args = p.parse_args()
    cache = args.folder
    w = read(cache / "wells.csv")
    c = read(cache / "solvents.csv")
    check(LINCS / "geneinfo_beta.txt")
    g = read(LINCS / "geneinfo_beta.txt", sep="\t")
    symbols = read(REPOS["copd"] / "mechanisms/direction.csv").gene.to_list()
    g = g[g.feature_space.eq("landmark")].set_index("gene_symbol").loc[symbols]
    if len(g) != 978 or not g.gene_id.is_unique:
        raise ValueError("Gene mapping")
    for name, u in [
        ("controls", c.sample_id),
        ("instances", w.sample_id),
        ("profiles", w.sig_id),
    ]:
        if args.only and args.only != name:
            continue
        extract(
            cache,
            name,
            sorted(set(u)),
            symbols,
            g.gene_id.astype(str).to_list(),
            args.workers,
        )
