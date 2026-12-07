"""Extract matched outcomes from primary reports. Use an external source cache."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
FILES = {
    "study1.pdf": (
        "https://yoda.yale.edu/wp-content/uploads/2023/02/nct00236574.pdf",
        "a58082978ee9aa07a6f9c9d6f3e44621f43fd648c4f2aaf53fdf624d11e6feed",
    ),
    "study2.pdf": (
        "https://yoda.yale.edu/wp-content/uploads/2023/02/nct00236431.pdf",
        "029eb4a921696a3cc22b83a9aca7bc1465c6de6dca122b03fa10bdfcc8a6f8cd",
    ),
    "label.pdf": (
        "https://boletin.anmat.gob.ar/septiembre_2014/Dispo_6630-14.pdf",
        "50ed09653c4bca2c9de9663ce33bf6952b3702994879bb0f04e56166e0d5fea7",
    ),
    "paper.json": (
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID%3A18322263&format=json&resultType=core",
        None,
    ),
    "adregistry.json": ("https://clinicaltrials.gov/api/v2/studies/NCT00679627", None),
    "retrieval-registry.json": (
        "https://clinicaltrials.gov/api/v2/studies/NCT00297414",
        None,
    ),
}


def numbers(pattern, text, cast=int):
    match = re.search(pattern, text, re.IGNORECASE)
    if not match:
        raise ValueError(f"Could not verify source fields: {pattern}")
    return [cast(g) for g in match.groups()]


def pages(file):
    raw = subprocess.check_output(["pdftotext", "-layout", str(file), "-"], text=True)
    return [" ".join(page.split()) for page in raw.split("\f")]


def extract(cache, download):
    cache.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in FILES.items():
        path = cache / name
        if download:
            with urlopen(url, timeout=60) as stream:
                data = stream.read()
            if sha and hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(f"Published PDF changed: {url}")
            path.write_bytes(data)
        if sha and hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected source file: {path}")
    paper = json.loads((cache / "paper.json").read_text())["resultList"]["result"][0]
    assert paper["id"] == "18322263"
    abstract = paper["abstractText"]
    reports = []
    for index, (name, spelled, active) in enumerate(
        [("study1.pdf", "Fifty-nine", 59), ("study2.pdf", "Eighty-six", 86)], 1
    ):
        pg = pages(cache / name)
        alltext = " ".join(pg)
        assert "log-rank test" in pg[1] and "Meier curves" in pg[1]
        (randomized,) = numbers(
            r"([\d,]+) (?:subjects )?randomized",
            pg[0],
            lambda v: int(v.replace(",", "")),
        )
        (efficacy,) = numbers(
            r"([\d,]+) subjects were analyzed for efficacy",
            pg[0],
            lambda v: int(v.replace(",", "")),
        )
        (safety,) = numbers(
            r"and ([\d,]+) (?:were analyzed )?for safety",
            pg[0],
            lambda v: int(v.replace(",", "")),
        )
        an, pe, pn = numbers(
            spelled
            + r" \(\d+%\) of (\d+) galantamine subjects converted .*?compared with (\d+) \(\d+%\) of (\d+) placebo subjects",
            pg[1],
        )
        percent = numbers(
            rf"Study {index}: ([\d.]+)% \[galantamine\] vs ([\d.]+)% \[placebo\], p = ([\d.]+)",
            abstract,
            lambda v: float(v.rstrip(".")),
        )
        assert f"by Month 24 (p={percent[2]:.3f})" in pg[1]
        exit_pct = numbers(
            r"Discontinuations due to treatment-emergent adverse events were higher in the galantamine group \((\d+)%\) than placebo (?:group )?\((\d+)%\)",
            alltext,
        )
        nausea = numbers(
            r"reported more often for galantamine \((\d+)%\) than placebo \((\d+)%\)",
            pg[2],
        )
        assert (
            "ADCS-ADL/MCI, ADAS-cog/11" in pg[1]
            and "no differences in treatment effect" in pg[1]
        )
        reports.append(
            {
                "study": index,
                "randomized": randomized,
                "safety": safety,
                "efficacy": efficacy,
                "documented": [active, pe],
                "analyzed": [an, pn],
                "published_percent": percent[:2],
                "logrank_p": percent[2],
                "withdrawals_ae_percent": exit_pct,
                "nausea_percent": nausea,
            }
        )
    label = pages(cache / "label.pdf")[10]
    early = numbers(
        r"galantamina \((\d+)/(\d+)\) que al placebo \((\d+)/(\d+)\)", label
    )
    within = numbers(
        r"había (\d+) en el grupo con galantamina y (\d+) en el grupo placebo", label
    )
    control, active = numbers(
        r"24 meses registró (\d+) muertes .*?placebo, comparadas con (\d+) muertes",
        label,
    )
    all_deaths = numbers(
        r"102 muertes, (\d+) en el grupo tratado con galantamina y (\d+) en el grupo tratado con placebo",
        label,
    )
    retrieval = json.loads((cache / "retrieval-registry.json").read_text())
    identity = retrieval["protocolSection"]["identificationModule"]
    assert identity["nctId"] == "NCT00297414"
    assert "GAL-COG-3002" in {row["id"] for row in identity["secondaryIdInfos"]}
    assert (
        "vital status"
        in retrieval["protocolSection"]["descriptionModule"]["detailedDescription"]
    )
    established = {}
    trial = json.loads((cache / "adregistry.json").read_text())
    measures = trial["resultsSection"]["outcomeMeasuresModule"]["outcomeMeasures"]
    for key, name, timeframe in [
        (
            "MMSE",
            "Change From Baseline in the Mini-Mental State Examination (MMSE) Score",
            "Baseline, Month 24",
        ),
        (
            "DAD",
            "Change From Baseline in Disability Assessment in Dementia (DAD) Scores",
            "Baseline, Month 24",
        ),
        ("deaths", "The Number of Deaths Reported in Participants", "Up to 2 years"),
    ]:
        (m,) = [
            m for m in measures if m["title"] == name and m["timeFrame"] == timeframe
        ]
        ids = {g["title"]: g["id"] for g in m["groups"]}
        vals = {
            x["groupId"]: float(x["value"])
            for x in m["classes"][0]["categories"][0]["measurements"]
        }
        ns = {x["groupId"]: int(x["value"]) for x in m["denoms"][0]["counts"]}
        keys = [ids["Galantamine"], ids["Placebo"]]
        established[key] = {
            "n": [ns[k] for k in keys],
            "value": [vals[k] for k in keys],
            "analysis": m["analyses"][0],
        }
    return {
        "arms": ["galantamine", "placebo"],
        "mci": reports,
        "mci_mortality": {
            "n": early[1::2],
            "initial": early[::2],
            "through_30_days_after_stopping": within,
            "retrieved_24_months": [active, control],
            "retrieved_all": all_deaths,
        },
        "established_dementia": established,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data = (
        json.dumps(extract(args.cache, args.download), indent=2, allow_nan=False) + "\n"
    )
    path = ROOT / "evidence.json"
    if args.write:
        path.write_text(data)
    else:
        assert data == path.read_text()
