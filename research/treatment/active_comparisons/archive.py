"""Archive only aggregate trial results. The input release and tables are fixed."""

import argparse
import csv
import gzip
import hashlib
import json
import sys
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAMP = "2026-12-17T10:00:07"
DATA = ROOT / "registry.json.gz"


def read(path):
    p = ROOT / path
    with (gzip.open if p.suffix == ".gz" else open)(
        p, "rt", encoding="utf-8", newline=""
    ) as stream:
        return list(csv.DictReader(stream))


def emit(name, rows, check):
    buf = StringIO()
    out = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    raw = buf.getvalue().encode("utf-8")
    path = ROOT / name
    if check:
        if path.read_bytes() != raw:
            raise ValueError(f"Outdated {name}")
    else:
        path.write_bytes(raw)


def unique(rows, field="trial"):
    out = {r[field]: r for r in rows}
    if len(rows) != len(out):
        raise ValueError(f"Repeated {field}")
    return out


def studies():
    chosen = unique(read("selection.csv"))
    directory = unique(read("../hidden_measures/directory.csv.gz"))
    drugs = unique(read("../hidden_measures/medicines.csv"), "key")
    out = {}
    for path, col, flag in [
        ("direct_trials/review", "design", "alternative"),
        ("other_trials/review", "role", "active alternative"),
        ("paired_trials/design", "design_review", "active comparison"),
    ]:
        for r in read("../" + path + ".csv"):
            if r[col] != flag:
                continue
            n, k = r["trial"], r["key"]
            if drugs[k]["name"] != r["name"]:
                raise ValueError(k)
            links = out.setdefault(n, {})
            links.setdefault(k, []).append(path)
    if set(out) != set(chosen):
        raise ValueError("Changed trial list")
    return {
        n: {
            **chosen[n],
            "drugs": out[n],
            "prior_target": directory[n]["target"],
            "updated": directory[n]["updated"],
        }
        for n in chosen
    }, drugs


def load():
    with gzip.open(DATA, "rt", encoding="utf-8") as f:
        obj = json.load(f)
    chosen, _ = studies()
    if obj["release"] != STAMP or obj["trials"].keys() != chosen.keys():
        raise ValueError("Release or study list changed")
    return obj["trials"]


def extract(root):
    if json.loads((root / "version.json").read_bytes())["dataTimestamp"] != STAMP:
        raise ValueError("Different registry release. Retain the archived tables.")
    trials = {}
    for n, s in studies()[0].items():
        digest = {}

        def get(folder, n=n, s=s, digest=digest):
            raw = (root / folder / (n + ".json")).read_bytes()
            digest[folder] = hashlib.sha256(raw).hexdigest()
            r = json.loads(raw)
            p = r["protocolSection"]
            if (
                p["identificationModule"]["nctId"] != n
                or p["statusModule"]["lastUpdatePostDateStruct"]["date"] != s["updated"]
                or not r["hasResults"]
            ):
                raise ValueError(n)
            return r

        p = get("protocol")["protocolSection"]
        a = get("context")["protocolSection"]["eligibilityModule"]
        r = get("results")["resultsSection"]
        ix = [int(s["index"])]
        if n == "NCT01451749":
            ix += [0, 1]
        status = p["statusModule"]
        events = r.get("adverseEventsModule", {})
        trials[n] = {
            "sha256": digest,
            "title": p["identificationModule"]["briefTitle"],
            "conditions": p["conditionsModule"]["conditions"],
            "dates": {
                k: status.get(k + "DateStruct", {}).get("date", "")
                for k in ["start", "primaryCompletion", "completion"]
            },
            "design": p["designModule"]["designInfo"],
            "age": a.get("minimumAge", ""),
            "sex": a.get("sex", ""),
            "results": {
                str(i): r["outcomeMeasuresModule"]["outcomeMeasures"][i] for i in ix
            },
            "safety": {
                k: events[k]
                for k in [
                    "eventGroups",
                    "timeFrame",
                    "description",
                    "frequencyThreshold",
                ]
                if k in events
            },
            "flow": {
                k: r["participantFlowModule"].get(k, []) for k in ["groups", "periods"]
            },
        }
    return {"release": STAMP, "trials": trials}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        sys.path.insert(0, str(ROOT.parent / "direct_trials"))
        from fetch import CONTEXT, EFFECTS, PROTOCOL, collect, get

        if get("version")["dataTimestamp"] != STAMP:
            raise ValueError("Registry has moved on. Use the archive.")
        collect(
            set(studies()[0]),
            args.root,
            [("results", EFFECTS), ("context", CONTEXT), ("protocol", PROTOCOL)],
        )
    data = extract(args.root)
    if args.check:
        if load() != data["trials"]:
            raise ValueError("Published values changed")
    else:
        raw = (
            json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            + "\n"
        ).encode()
        DATA.write_bytes(gzip.compress(raw, mtime=0))
    print(len(data["trials"]), "studies checked")
