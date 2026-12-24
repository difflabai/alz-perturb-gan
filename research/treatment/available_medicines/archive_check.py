"""Compare original and then-current outcome fields in selected classic registry tables."""

from __future__ import annotations

import argparse
import re
import time
from collections import Counter
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path

import registry
from expanded import FOLDER
from extract import tsv
from registry import HERE, check, read_csv
from verify import SHA, unique

HISTORY = FOLDER / "history"
CAPTURE = re.compile(
    r"https://web\.archive\.org/web/(\d{14})/https?://(?:www\.)?clinicaltrials\.gov/ct2/show/record/(NCT[0-9]{8})"
)
HEADINGS = (
    "Current Primary",
    "Original Primary",
    "Current Secondary",
    "Original Secondary",
)


def studies():
    result = {
        r["nct_id"]
        for f in ("groups.tsv", "extension/groups.tsv", "extension/supplement.tsv")
        for r in tsv(f)
    }
    result.update(["NCT00046254", "NCT03449459", "NCT04065061"])
    check(len(result) == 79, "Different historical panel")
    return sorted(result)


def subdate(field):
    match = re.search(r"\(submitted: ([A-Za-z]+ [0-9]+, [0-9]{4})\)", field)
    if match:
        return datetime.strptime(match[1], "%B %d, %Y").date().isoformat()
    return ""


def relation(old, new):
    if old in ("Not Provided", ""):
        return "missing"
    if old == "Same as current":
        return "marked_same"
    if old == new:
        return "same_text"
    return "separate_text"


def fields(raw, nct):
    from bs4 import BeautifulSoup

    def clean(cell):
        return " ".join(cell.get_text(" ").split())

    html = BeautifulSoup(raw, "html.parser", from_encoding="utf-8")
    found = []
    for tr in html.find_all("tr"):
        cells = tr.find_all(["th", "td"], recursive=False)
        if len(cells) == 2:
            found.append(tuple(clean(c) for c in cells))

    def pick(pattern, required=True):
        options = [(k, v) for k, v in found if re.match(pattern, k)]
        if not options and not required:
            return ("", "")
        check(len(options) == 1, f"{nct} ambiguous field {pattern}")
        return options[0]

    check(pick(r"NCT (?:Number|ID)\b")[1] == nct, "Check historical identity")
    return {
        **{k: pick(k + " Outcome") for k in HEADINGS},
        "enrollment": pick(r"(?:(?:Actual|Estimated) )?Enrollment\b", False),
        "planned": pick(r"Original (?:Estimated )?Enrollment\b", False),
    }


def summary(entries):
    result = {}
    for part in ("Primary", "Secondary"):
        old, prior = entries["Original " + part]
        new, now = entries["Current " + part]
        key = part.lower()
        result[key] = relation(prior, now)
        result[key + "_original_date"] = subdate(old)
        result[key + "_capture_submit_date"] = subdate(new)
    for field in ("planned", "enrollment"):
        text = entries[field][1]
        check(
            text in ("", "Not Provided", "Same as current") or text.isdigit(),
            "Enrollment description changed",
        )
        result[field] = text if text.isdigit() else ""
    if entries["planned"][1] == "Same as current":
        result["planned"] = result["enrollment"]
    result["field_sha256"] = registry.digest(entries)
    return result


def capture_date(nct, url):
    m = CAPTURE.fullmatch(url)
    check(m and m[2] == nct, "Archive URL does not match the study")
    return datetime.strptime(m[1], "%Y%m%d%H%M%S").date().isoformat()


def project(cache, nct, url):
    study = registry.load(cache / "trials", nct)
    p = study["protocolSection"]
    info = p["designModule"]["enrollmentInfo"]
    status = p["statusModule"]
    current = {
        "nct_id": nct,
        "submitted": status["studyFirstSubmitDate"],
        "start": status.get("startDateStruct", {}).get("date", ""),
        "primary_completion": status.get("primaryCompletionDateStruct", {}).get(
            "date", ""
        ),
        "latest_post": status["lastUpdatePostDateStruct"]["date"],
        "latest_n": str(info["count"]),
        "latest_type": info.get("type", ""),
        "protocol_sha256": registry.digest(p),
    }
    captured = ""
    if url:
        captured = capture_date(nct, url)
        old = summary(fields((cache / "history" / (nct + ".html")).read_bytes(), nct))
    else:
        empty = summary({key: ("", "") for key in (*HEADINGS, "planned", "enrollment")})
        old = {key: "" for key in empty}
    return {**current, "capture": captured, **old, "archived_table": url}


def fetch(cache, rows):
    s = registry.session()
    (cache / "trials").mkdir(exist_ok=True, parents=True)
    (cache / "history").mkdir(exist_ok=True, parents=True)
    for r in rows:
        k = r["nct_id"]
        if not (cache / "trials" / (k + ".json")).exists():
            v = registry.get(s, "studies/" + k)
            check(
                registry.identity(v) == k
                and registry.digest(v["protocolSection"]) == r["protocol_sha256"],
                "Need the dated protocol",
            )
            registry.archive(cache / "trials", v)
            time.sleep(0.4)
        url = r["archived_table"]
        page = cache / "history" / (k + ".html")
        if url and not page.exists():
            capture_date(k, url)
            resp = s.get(url, timeout=(15, 45))
            resp.raise_for_status()
            check(
                resp.url == url
                and summary(fields(resp.content, k))["field_sha256"]
                == r["field_sha256"],
                f"Changed archive field for {k}",
            )
            page.write_bytes(resp.content)
            time.sleep(2)


def document_url(r):
    nct = r["nct_id"]
    file = r["file"]
    check(nct in studies(), "Unexpected trial")
    if nct == "NCT01984164" and re.fullmatch(
        r"jamanetwopen-3-e2012252-s00[12]\.pdf", file
    ):
        return "https://pmc-oa-opendata.s3.amazonaws.com/PMC7411539.1/" + file
    check(
        re.fullmatch(r"(?:Prot_SAP|Prot|SAP)_[0-9]{3}\.pdf", file),
        "Trial document name",
    )
    return f"https://cdn.clinicaltrials.gov/large-docs/{nct[-2:]}/{nct}/{file}"


def document(cache, r, s=None):
    k = r["nct_id"]
    file = r["file"]
    url = document_url(r)
    target = cache / "plans" / (k + "-" + file)
    if s and not target.exists():
        target.parent.mkdir(exist_ok=True, parents=True)
        resp = s.get(url, timeout=(20, 90))
        resp.raise_for_status()
        check(
            resp.content.startswith(b"%PDF-")
            and sha256(resp.content).hexdigest() == r["sha256"],
            "Unexpected PDF",
        )
        target.write_bytes(resp.content)
        time.sleep(0.5)
    blob = target.read_bytes()
    check(blob.startswith(b"%PDF-"), "Expected PDF")
    stamp, upload = "", ""
    if file.startswith("jamanetwopen"):
        if file.endswith("s001.pdf"):
            stamp = "2020-01-07"
    else:
        study = registry.load(cache / "trials", k)
        docs = study["documentSection"]["largeDocumentModule"]["largeDocs"]
        (found,) = [d for d in docs if d["filename"] == file]
        check(
            found["size"] == len(blob) and (found["hasProtocol"] or found["hasSap"]),
            "Registry document",
        )
        stamp, upload = found["date"], found["uploadDate"]
    return {
        **r,
        "document_date": stamp,
        "registry_upload": upload,
        "bytes": str(len(blob)),
        "sha256": sha256(blob).hexdigest(),
        "url": url + "#page=" + r["page"],
    }


def verify_documents(cache, download):
    specs = tsv("extension/history/documents.tsv")
    files = read_csv(HISTORY / "documents.csv")
    pairs = {(r["nct_id"], r["file"]) for r in specs}
    check(len(pairs) == len(specs) == len(files) == 15, "Document selection")
    s = registry.session() if download else None
    for selection, ref in zip(specs, files, strict=True):
        check(
            selection.items() <= ref.items()
            and ref["url"] == document_url(ref) + "#page=" + ref["page"]
            and SHA.fullmatch(ref["sha256"]),
            "Document link",
        )
        if cache:
            check(document(cache, ref, s) == ref, "Document or version changed")


def manifest():
    return "".join(
        f"{sha256(f.read_bytes()).hexdigest()}  {f.name}\n"
        for f in sorted(HISTORY.iterdir())
        if f.suffix in {".csv", ".tsv"}
    )


def validate(cache=None, download=False):
    check(
        manifest() == (HISTORY / "SHA256SUMS").read_text(), "Historical table changed"
    )
    rows = read_csv(HISTORY / "records.csv")
    check([r["nct_id"] for r in rows] == studies(), "Historical scope")
    older = unique(
        read_csv(HERE / "tables/registry.csv")
        + read_csv(HERE / "tables/additional.csv"),
        "nct_id",
    )
    selected = unique(read_csv(FOLDER / "timing.csv"), "nct_id")
    for r in rows:
        k = r["nct_id"]
        check(SHA.fullmatch(r["protocol_sha256"]), "Modern protocol")
        if k in older:
            check(older[k]["protocol_sha256"] == r["protocol_sha256"], "Modern version")
        if k in selected:
            check(
                selected[k]["first_submission"] == r["submitted"],
                "Modern first submission",
            )
        if r["archived_table"]:
            check(
                r["capture"] == capture_date(k, r["archived_table"])
                and r["capture"] >= r["submitted"]
                and SHA.fullmatch(r["field_sha256"]),
                "Historical scope",
            )
            for part in ("primary", "secondary"):
                check(
                    r[part] in {"marked_same", "same_text", "separate_text", "missing"},
                    "Historical field",
                )
                for key in ("_original_date", "_capture_submit_date"):
                    if r[part + key]:
                        check(
                            date.fromisoformat(r[part + key])
                            <= date.fromisoformat(r["capture"]),
                            "Future submission",
                        )
        else:
            check(
                not any(
                    r[v] for v in ("capture", "primary", "secondary", "field_sha256")
                ),
                "Missing table",
            )
    reading = unique(tsv("extension/history/readings.tsv"), "nct_id")
    check(
        reading.keys()
        == {r["nct_id"] for r in rows if r["primary"] == "separate_text"},
        "Missing interpretation",
    )
    check(
        Counter(r["reading"] for r in reading.values())
        == {"retained": 24, "scope": 10, "added": 5, "reordered": 1},
        "Check reading",
    )
    check(
        Counter(r["primary"] for r in rows)
        == {
            "marked_same": 19,
            "same_text": 1,
            "separate_text": 40,
            "missing": 9,
            "": 10,
        },
        "Archive count",
    )
    check(
        sum(bool(r["capture"]) and r["capture"] < r["latest_post"] for r in rows) == 33,
        "Later updates",
    )
    if download:
        check(cache, "Specify a cache")
        fetch(cache, rows)
    if cache:
        for r in rows:
            check(
                r == project(cache, r["nct_id"], r["archived_table"]),
                "Archive replay failed " + r["nct_id"],
            )
    verify_documents(cache, download)
    for part in ("primary", "secondary"):
        print(part, Counter(r[part] or "no_capture" for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, help="Read local HTML and registry records")
    p.add_argument(
        "--download",
        action="store_true",
        help="Retrieve absent files for the recorded captures",
    )
    args = p.parse_args()
    validate(args.cache, args.download)
