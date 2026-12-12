"""Fetch the chemical model. US listings are optional and never used as model inputs."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import requests

HERE = Path(__file__).resolve().parent
REV = "66b895cab8adebea0cb59a8effa66b2020f204ca"
REPO = "DeepChem/ChemBERTa-77M-MTR"
FILES = (
    "config.json",
    "pytorch_model.bin",
    "merges.txt",
    "vocab.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "added_tokens.json",
)
FDA = "https://api.fda.gov/download.json"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(url, path, expected=None):
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(path.suffix + ".incomplete")
        for n in range(4):
            try:
                with requests.get(url, timeout=(12, 150), stream=True) as r:
                    r.raise_for_status()
                    with tmp.open("wb") as f:
                        for b in r.iter_content(1 << 20):
                            f.write(b)
                if expected and sha(tmp) != expected:
                    raise ValueError("File hash mismatch " + path.name)
                if path.suffix == ".zip":
                    with ZipFile(tmp) as z:
                        assert len(z.namelist()) == 1
                tmp.replace(path)
                break
            except (OSError, requests.RequestException) as err:
                print(type(err).__name__, path.name, n, flush=True)
                if n == 3:
                    raise
                time.sleep(2**n)
    if expected and sha(path) != expected:
        raise ValueError("Recorded digest mismatch " + path.name)
    print(path.name, path.stat().st_size, flush=True)
    return path


def fetch(root):
    url = f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true"
    model = json.loads(get(url, root / "model.json").read_text())
    assert model["sha"] == REV
    blobs = {r["rfilename"]: r for r in model["siblings"]}
    for name in FILES:
        f = blobs[name]
        path = get(
            f"https://huggingface.co/{REPO}/resolve/{REV}/{name}",
            root / "model" / name,
            f.get("lfs", {}).get("sha256"),
        )
        assert path.stat().st_size == f["size"]
        if not f.get("lfs"):
            body = path.read_bytes()
            assert (
                hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest()
                == f["blobId"]
            )
    return [root / "model" / name for name in FILES]


def exports(root):
    meta = json.loads(get(FDA, root / "fda_download.json").read_text())["results"][
        "drug"
    ]
    paths = []
    for k in ("orangebook", "drugsfda", "label"):
        assert meta[k]["export_date"] == "2026-12-11"
        for p in meta[k]["partitions"]:
            url = p["file"]
            assert url.startswith("https://download.open.fda.gov/drug/" + k + "/")
            paths.append((url, root / url.rsplit("/", 1)[-1]))
    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(lambda u: get(*u), paths))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--source", choices=["model", "fda", "all"], default="model")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    bundle = []
    if a.source != "fda":
        bundle.extend(fetch(a.folder))
    if a.source != "model":
        bundle.extend(exports(a.folder))
    if a.source == "all":
        text = "".join(
            sha(p) + "  " + str(p.relative_to(a.folder)) + "\n" for p in bundle
        )
        dest = HERE / "sources.sha256"
        if a.write:
            dest.write_text(text)
        assert text == dest.read_text()
