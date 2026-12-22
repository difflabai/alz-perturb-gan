"""Freeze an outcome-free input matrix and labels from the two other projects only."""

import argparse
import csv
import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "rank_transfer"
HELD = "alz"
COMMITS = {
    "copd": "00bb9bd8a33ead3b810e21f6d8608f70548f936d",
    "osteo": "55e71156c9dd5ab523bc105daca9eec2586c937a",
    "alz": "66def00cfad692ae675aaa72436dc9f7bf74b499",
}
NAMES = {
    "copd": "copd-perturb-gan",
    "osteo": "osteoporosis-perturb-gan",
    "alz": "alz-perturb-gan",
}
VARS = {"copd": "LUNG", "osteo": "BONE", "alz": "NEURON"}
COUNT = {"copd": 25, "osteo": 4, "alz": 39}
SLOTS = {"copd": 4, "osteo": 2, "alz": 4}
FEATURES = [
    "generated",
    "direct",
    "projected",
    "gene_generated",
    "gene_direct",
    "gene_projected",
    "balanced_generated",
    "balanced_direct",
    "balanced_projected",
    "short_generated",
    "short_direct",
    "short_projected",
    "decoded_generated",
    "decoded_direct",
    "decoded_projected",
    "delta_generated",
]
META = ["disease", "parent", "trial", "name", "block", "targets", "family"]
MATRIX = OUTPUT / "features.csv"
LABELS = OUTPUT / "training.csv"
PROOF = OUTPUT / "sources.json"
SOURCE = "research/treatment/current_v17/"
FILES = ["full_decoder/ranks.csv", "everyday/panel.csv", "everyday/dependence.csv"]
RULES = HERE / "RANK_TRANSFER_PLAN.md"


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def digest(path):
    return sha(path.read_bytes())


def write(path, payload, check):
    if check:
        if not path.exists() or path.read_bytes() != payload:
            raise ValueError("Changed " + path.name)
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(payload)


def store_json(path, data, check):
    write(
        path,
        (json.dumps(data, allow_nan=False, indent=2, sort_keys=True) + "\n").encode(),
        check,
    )


def save(path, values, check):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(values[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(values)
    write(path, buffer.getvalue().encode(), check)


def parse(data):
    return list(csv.DictReader(io.StringIO(data.decode(), newline="")))


def read(path):
    return parse(path.read_bytes())


def group(data):
    """Transitive target or shared connectivity group. Empty targets never match."""
    labels = {r["parent"]: r["parent"] for r in data}
    if len(labels) != len(data):
        raise ValueError("A parent appears twice")
    members = {}
    for r in data:
        tokens = sorted((set(r["targets"].split("|")) - {""}) | {r["block"]})
        for token in tokens:
            a = labels[r["parent"]]
            b = labels[members.setdefault(token, r["parent"])]
            if a != b:
                labels = {
                    k: (min(a, b) if v in {a, b} else v) for k, v in labels.items()
                }
    return [dict(r, family=labels[r["parent"]]) for r in data]


def inputs(d, files):
    panel = parse(files["everyday/panel.csv"])
    targets = parse(files["everyday/dependence.csv"])
    rankings = parse(files["full_decoder/ranks.csv"])
    rosters = [x["key"] for x in panel]
    if len(set(rosters)) != COUNT[d] or len(rosters) != COUNT[d]:
        raise ValueError("Changed parent set")
    props = {}
    for a in panel:
        parent = a["key"]
        # Preserve the two structure-verified exceptions in everyday_screen.py.
        overrides = {
            "CHEMBL190": "ZFXYFBGIUFBOJW-UHFFFAOYSA-N",
            "CHEMBL4297586": "YBZSGIWIPOUSHY-UHFFFAOYSA-N",
        }
        if parent in overrides and overrides[parent] != a["inchikey"]:
            raise ValueError("Identity changed")
        if (
            (a["kind"] != "Small molecule" and parent not in overrides)
            or a["um"] != "1"
            or len(a["inchikey"]) != 27
        ):
            raise ValueError("Check identity or prompt")
        t = sorted({r["target"] for r in targets if r["parent"] == parent})
        props[parent] = {
            "disease": d,
            "parent": parent,
            "trial": "",
            "name": "",
            "block": a["inchikey"][:14],
            "targets": "|".join(t),
            "family": "",
        }
    for method in FEATURES + ["enrolled"]:
        q = [r for r in rankings if r["panel"] == "daily" and r["method"] == method]
        if len(q) != len(props) or {r["parent"] for r in q} != set(props):
            raise ValueError("Different molecule lists")
        for i, r in enumerate(
            sorted(q, key=lambda r: (-float(r["score"]), r["parent"]))
        ):
            a = props[r["parent"]]
            if (
                int(r["rank"]) != i + 1
                or r["picked"] != str(i < SLOTS[d])
                or not r["trial"].startswith("NCT")
            ):
                raise ValueError("Source order changed")
            if a["trial"] and (a["trial"], a["name"]) != (r["trial"], r["drug"]):
                raise ValueError("Changed trial")
            a.update(trial=r["trial"], name=r["drug"])
            a[method] = r["score"]
    return [props[p] for p in sorted(props)]


def validate(t, y):
    if (
        Counter(a["disease"] for a in t) != Counter(COUNT)
        or t != group(t)
        or len({r["trial"] for r in t}) != len(t)
    ):
        raise ValueError("Changed candidates")
    if list(t[0]) != META + FEATURES + ["enrolled"]:
        raise ValueError("Unexpected input columns")
    held = {r["family"] for r in t if r["disease"] == HELD}
    allowed = {
        (r["disease"], r["parent"], r["trial"])
        for r in t
        if r["disease"] != HELD and r["family"] not in held
    }
    if any(
        set(r) != {"disease", "parent", "trial", "outcome"}
        or r["outcome"] not in {"pass", "fail"}
        for r in y
    ):
        raise ValueError("Expected only observed training outcomes")
    keys = {(r["disease"], r["parent"], r["trial"]) for r in y}
    if (
        len(keys) != len(y)
        or not keys <= allowed
        or any(
            {r["outcome"] for r in y if r["disease"] == d} != {"pass", "fail"}
            for d in COUNT
            if d != HELD
        )
    ):
        raise ValueError("Wrong labels, study or overlapping group")


def manifest():
    return {
        str(p.relative_to(HERE.parent)): digest(p)
        for p in (
            RULES,
            Path(__file__),
            MATRIX,
            LABELS,
            HERE / "active_release.py",
            HERE.parent / "formulation.active.json",
        )
    }


def locked():
    cfg = json.loads(PROOF.read_bytes())
    if cfg["held"] != HELD or cfg["inputs"] != manifest() or cfg["commits"] != COMMITS:
        raise ValueError("Input checksum changed")
    t = read(MATRIX)
    y = read(LABELS)
    validate(t, y)
    return t, y


def payload(d, f, remote):
    if d == HELD and f not in FILES:
        raise ValueError("Held outcomes are separate")
    if remote:
        url = f"https://raw.githubusercontent.com/difflabai/{NAMES[d]}/{COMMITS[d]}/{SOURCE}{f}"
        with urlopen(url, timeout=60) as reply:
            return reply.read()
    root = Path(os.environ[VARS[d]]) / SOURCE if d != HELD else HERE
    return (root / f).read_bytes()


def prepare(check, remote):
    files = {}
    results = {}
    data = []
    for d in COUNT:
        items = {k: payload(d, k, remote) for k in FILES}
        data.extend(inputs(d, items))
        if d != HELD:
            name = "everyday/results.csv"
            items[name] = payload(d, name, remote)
            for r in parse(items[name]):
                if r["selected"] != "True":
                    continue
                key = d, r["parent"], r["trial"]
                if key in results or r["outcome"] not in {"pass", "fail", "unknown"}:
                    raise ValueError("Duplicate or unexpected label")
                results[key] = r["outcome"]
        files[d] = {k: sha(v) for k, v in items.items()}
    data = group(data)
    held = {r["family"] for r in data if r["disease"] == HELD}
    y = []
    removed = []
    for r in data:
        d, p, n = [r[k] for k in ("disease", "parent", "trial")]
        if d == HELD:
            continue
        if r["family"] in held:
            removed.append(n)
        elif results[d, p, n] != "unknown":
            y.append(
                {"disease": d, "parent": p, "trial": n, "outcome": results[d, p, n]}
            )
    validate(data, y)
    save(MATRIX, data, check)
    save(LABELS, y, check)
    info = {
        "held": HELD,
        "inputs": manifest(),
        "commits": COMMITS,
        "sources": files,
        "excluded": removed,
    }
    store_json(PROOF, info, check)
    print(
        HELD,
        len(data),
        "drugs",
        len(y),
        "training labels",
        len(removed),
        "shared family exclusions",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--remote", action="store_true")
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--local", action="store_true")
    args = cli.parse_args()
    if args.remote and (args.local or not args.check):
        cli.error("Use --remote --check to compare with pinned commits")
    if args.local or args.remote:
        prepare(args.check, args.remote)
    elif args.check:
        locked()
    else:
        cli.error("Use --check or --local")
