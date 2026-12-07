"""Read the two final EU results forms, including the EVOKE+ scanned tables."""

import argparse
import hashlib
import io
import re
import subprocess
import tempfile
from pathlib import Path

import requests
from PIL import Image, ImageOps
from progression import ARMS, ROOT, record

API = "https://euclinicaltrials.eu/ctis-public-api"
DOCUMENTS = {
    "evoke": (
        "2023-506919-18-00",
        "4af51302-b934-40be-834c-f61309ba9f26",
        "95496eecadc069e57dc29ca581c8b229571fdbb00fa7c9dbaaf5ef7555d53bc8",
    ),
    "plus": (
        "2023-506918-45-00",
        "c9e25d05-b669-465f-bade-b141df3b02ba",
        "97db490e62b3448b7242e367c5bafb934a76dc0e2a4358ab11d464397651c4df",
    ),
}


def scan_number(image, x, y, width):
    crop = image.crop((x - 4, y - 10, x + width, y + 10)).resize(((width + 4) * 5, 100))
    buf = io.BytesIO()
    ImageOps.autocontrast(crop).save(buf, format="PNG")
    read = subprocess.run(
        [
            "tesseract",
            "stdin",
            "stdout",
            "--psm",
            "7",
            "-c",
            "tessedit_char_whitelist=-.0123456789",
        ],
        input=buf.getvalue(),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return float(read.stdout.strip())


def extract(trial, path):
    result = {}
    for endpoint, page in [("cdr_sb", 14 if trial == "plus" else 13), ("adl", 15)]:
        if trial == "evoke":
            # The CDR result straddles pages 13 and 14.
            txt = subprocess.check_output(
                [
                    "pdftotext",
                    "-layout",
                    "-f",
                    str(page),
                    "-l",
                    str(max(page, 14)),
                    path,
                    "-",
                ],
                text=True,
            )
            n = re.search(r"(\d+) Participants\s+(\d+) Participants", txt)
            values = re.search(
                r"^\s*(-?\d+\.\d+)\s+(\d+\.\d+)\s+(-?\d+\.\d+)\s+(\d+\.\d+)\s*$",
                txt,
                re.MULTILINE,
            )
            if n is None or values is None:
                raise ValueError("Missing registry outcome")
            counts = list(map(int, n.groups()))
            row = list(map(float, values.groups()))
        else:
            base = path.parent / endpoint
            subprocess.run(
                [
                    "pdftoppm",
                    "-f",
                    str(page),
                    "-l",
                    str(page),
                    "-scale-to",
                    "1100",
                    "-singlefile",
                    "-png",
                    path,
                    base,
                ],
                check=True,
            )
            with Image.open(base.with_suffix(".png")) as raw:
                image = raw.convert("L")
            if image.size != (850, 1100):
                raise ValueError("Registry scan changed")
            y, ny = (309, 144) if endpoint == "cdr_sb" else (801, 365)
            counts = [int(scan_number(image, x, ny, 27)) for x in (336, 568)]
            row = [scan_number(image, x, y, 41) for x in (336, 441, 568, 672)]
        result[endpoint] = {
            arm: {"n": n, "mean": row[i * 2], "sd": row[i * 2 + 1]}
            for i, (arm, n) in enumerate(zip(ARMS, counts, strict=True))
        }
    return result


def registry(cache):
    with tempfile.TemporaryDirectory() as folder:
        pdf = Path(folder) / "trial.pdf"
        data = {}
        for trial, (ct, uuid, digest) in DOCUMENTS.items():
            if cache:
                raw = (
                    cache / ("final-a.pdf" if trial == "evoke" else "final-b.pdf")
                ).read_bytes()
            else:
                meta = requests.get(f"{API}/documents/{ct}/{uuid}/download", timeout=40)
                meta.raise_for_status()
                response = requests.get(meta.json()["url"], timeout=60)
                response.raise_for_status()
                raw = response.content
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Recheck updated registry report for {ct}")
            pdf.write_bytes(raw)
            data[trial] = extract(trial, pdf)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    record(ROOT / "registry.json", registry(args.cache), args.write)
