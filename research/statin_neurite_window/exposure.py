"""Check the PK and label sources and bound the exposure needed at the reporter EC50."""

import argparse
import csv
import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "pk.xml": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC4460194.1/PMC4460194.1.xml",
        "a6e4a2ea545fe1df82873813c316f2642ddace68ac57dd0364d2aa8e0a667670",
    ),
    "pk-review.pdf": (
        "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2017/208379Orig1s000ClinPharmR.pdf",
        "7a30d2832b730dceae165b95de52622429199d94ea5b2dd3fa1e913682c08276",
    ),
    "livalo.xml": (
        "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/44dcbf97-99ec-427c-ba50-207e0069d6d2.xml",
        "62d763d66d086f4f23a3a88b5ac232f98416662c1d42699ab08dc82e9e50c12e",
    ),
}


def load_source(name, cache):
    url, digest = SOURCES[name]
    if cache:
        data = (cache / name).read_bytes()
    else:
        with urlopen(url, timeout=45) as stream:
            data = stream.read()
    assert hashlib.sha256(data).hexdigest() == digest
    return data


def text(element):
    return " ".join(" ".join(element.itertext()).split())


def exposures(cache):
    study = ET.fromstring(load_source("pk.xml", cache))
    table = next(t for t in study.iter("table") if "232.91" in text(t))
    peaks = next(row for row in table.iter("tr") if "C max" in text(row))
    values = [float(text(c).split()[0]) for c in peaks.findall("td")[1:]]
    assert values == [66.80, 106.09, 232.91, 90.99]
    label = ET.fromstring(load_source("livalo.xml", cache))
    assert (
        "mean percentage of protein-unbound pitavastatin was approximately 0.6%"
        in text(label)
    )
    review = subprocess.run(
        ["pdftotext", "-layout", "-", "-"],
        input=load_source("pk-review.pdf", cache),
        check=True,
        capture_output=True,
    )
    assert "82 ng/mL" in review.stdout.decode()
    result = {}
    with (ROOT / "s3_per_cell.csv").open() as f:
        per_cell = float(
            next(
                r["per_cell_ec50"]
                for r in csv.DictReader(f)
                if r["name"] == "Pitavastatin Calcium"
            )
        )
    with (ROOT / "s2_statins.csv").open() as f:
        bulk = float(
            next(
                r["ec50_uM"]
                for r in csv.DictReader(f)
                if r["name"] == "Pitavastatin Calcium"
            )
        )
    for name, ng_ml in [
        ("FDA_single_4mg", 82),
        ("study_single_4mg", values[2]),
        ("study_repeated_2mg", values[3]),
    ]:
        total = ng_ml / 421.46  # Molecular weight of the assayed parent acid, FDA GSRS.
        free = total * 0.006
        result[name] = {
            "total_peak_ng_mL": ng_ml,
            "total_peak_uM": total,
            "estimated_unbound_peak_nM": free * 1000,
            "S2_nominal_over_estimated_plasma_unbound": bulk / free,
            "S3_nominal_over_estimated_plasma_unbound": per_cell / free,
            "break_even_assay_unbound_percent_if_brain_Kpuu_one": 100 * free / per_cell,
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data = json.dumps(exposures(args.cache), indent=2) + "\n"
    dest = ROOT / "exposure.json"
    if args.write:
        dest.write_text(data)
    else:
        assert dest.read_text() == data
    print(
        "Verified parent-drug peaks, label binding and conditional free-exposure comparisons."
    )
