"""Replay fixed ordered CSV choices in the shared report format.

These are retrospective exports. The CSV files predate their corresponding
tests. Rebuilding a report creates no prospective evidence.
"""

import argparse
import csv
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path, **filters):
    with (HERE / path).open(newline="") as f:
        return [
            r for r in csv.DictReader(f) if all(r[k] == v for k, v in filters.items())
        ]


def result(v):
    return {
        "True": "pass",
        "False": "fail",
        "": "unknown",
        "hit": "pass",
        "miss": "fail",
        "unknown": "unknown",
    }[v]


def export(
    name,
    title,
    endpoint,
    comment,
    folder,
    commit,
    picks,
    scored,
    labels,
    identity,
    outcome,
    write=False,
    rule="rule",
    rank="rank",
):
    order = {name: [] for name in labels.values()}
    assert set(labels) == {r[rule] for r in picks}
    for r in sorted(picks, key=lambda r: int(r[rank])):
        values = order[labels[r[rule]]]
        assert int(r[rank]) == len(values) + 1
        key = identity(r)
        assert key and key not in values
        values.append(key)
    assert len({len(v) for v in order.values()}) == 1
    keys = {k for v in order.values() for k in v}
    outcomes = {}
    for r in scored:
        key = identity(r)
        if key in keys:
            v = outcome(r)
            assert v in {"pass", "fail", "unknown"} and outcomes.setdefault(key, v) == v
    assert outcomes.keys() == keys
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["id", "outcome"])
    writer.writerows(sorted(outcomes.items()))
    meta = {
        "title": title,
        "endpoint": endpoint,
        "design": f"{comment} Retrospective export of ordered choices committed at {commit} before scoring.",
        "source": f"research/treatment/{folder}/README.md",
    }
    path = HERE.parent / "rounds" / ("2026-12-12-" + name)
    for file, content in [
        ("picks.json", order),
        ("round.json", meta),
        ("outcomes.csv", buf.getvalue()),
    ]:
        text = (
            content
            if isinstance(content, str)
            else json.dumps(content, indent=2, ensure_ascii=False) + "\n"
        )
        target = path / file
        if write:
            path.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
        else:
            assert target.read_text() == text, target
    print(
        name,
        [
            (
                sum(outcomes[k] == "pass" for k in v),
                sum(outcomes[k] == "unknown" for k in v),
            )
            for v in order.values()
        ],
    )


def replay(write):
    export(
        "glia",
        "Do the same compounds preserve supporting cells?",
        "Neuron and glia thresholds met in at least two of three held repeats.",
        "Rat cell counts. Some examples from the study were known. These results do not measure memory.",
        "glia",
        "09472f4",
        read("glia/picks.csv", panel="all"),
        read("glia/selected.csv", panel="all"),
        {
            "direct": "Neuron response",
            "minimum": "Minimum margin",
            "tau_atp": "Tau and ATP networks",
            "p38": "MAPK14 annotation",
            "chem": "Structure regression",
            "target": "Target regression",
            "mixed": "Equal kernel mixture",
        },
        lambda r: r["code"],
        lambda r: result(r["confirmed"]),
        write,
        rule="method",
    )
    f = {"comparison": "new_connectivity", "primary": "True"}
    export(
        "mir132",
        "Transfer from the tau screen to miR-132",
        "At least 1.5 times the batch vehicle median and above every retained vehicle control.",
        "Primary analysis of new chemical structures. This is a reporter of RNA abundance.",
        "mir132",
        "c77fdb4",
        read("mir132/picks.csv", **f),
        read("mir132/scored_picks.csv", **f),
        {
            "network": "Tau and ATP networks",
            "precedent": "Nearest confirmed tau hit",
            "five_neighbors": "Five chemical neighbors",
            "ridge": "Chemical ridge",
        },
        lambda r: r["code"],
        lambda r: result(r["signal"]),
        write,
        rule="method",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    replay(p.parse_args().write)
