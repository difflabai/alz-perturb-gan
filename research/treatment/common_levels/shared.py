"""Compare each disease on the same levels. Keep the outcomes separate."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import subprocess
from collections import defaultdict
from itertools import combinations
from urllib.request import urlopen

from compare_levels import NAMES, audit, write

PINS = {
    "copd": ["LUNG", "copd-perturb-gan", "f9d746293c23a3e6452f1aeee080a074c2a0a0d4"],
    "osteo": [
        "BONE",
        "osteoporosis-perturb-gan",
        "b682a9eb040abefe41564bb05e1d78be71ff48b0",
    ],
    "alz": ["NEURON", "alz-perturb-gan", "f670eba209626ea1d537dd388eef8bcecd86bc7c"],
}


def fetch(study, file):
    key, slug, version = PINS[study]
    repo = os.environ.get(key)
    f = "research/treatment/" + file
    if repo:
        return subprocess.check_output(["git", "-C", repo, "show", version + ":" + f])
    url = f"https://raw.githubusercontent.com/difflabai/{slug}/{version}/{f}"
    with urlopen(url, timeout=60) as r:
        return r.read()


def records(study, checks):
    def source(file):
        raw = fetch(study, file)
        checks.append(
            {
                "study": study,
                "sha": PINS[study][2],
                "file": file,
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
        if file.endswith(".gz"):
            raw = gzip.decompress(raw)
        return raw.decode()

    def rows(file):
        return csv.DictReader(source(file).splitlines())

    d = {r["key"]: r for r in rows("clinical_levels/current.csv")}
    q = {
        r["key"]: r
        for r in rows("extended/enrolled.csv")
        if r["group"] in {"original", "added"}
    }
    if q.keys() != d.keys():
        raise ValueError(study)
    cutoff = json.loads(source("extended/summary.json"))["threshold"]
    pg = {
        (r["key"], float(r["pert_dose"])): float(r["separate"])
        for r in rows("extended/signals.csv.gz")
        if r["key"] in d
    }
    series = defaultdict(dict)
    for r in rows("extended/concentrations.csv.gz"):
        k = r["key"]
        if k not in d:
            continue
        level = float(r["pert_dose"])
        if level in series[k]:
            raise ValueError("Duplicate")
        if (float(r["score"]) > cutoff) != (r["outcome"] == "pass"):
            raise ValueError("Invalid score")
        series[k][level] = dict(
            r, dose=level, pg="pass" if pg[k, level] > cutoff else "fail"
        )
    if not d.keys() == series.keys():
        raise ValueError("Incomplete data")
    return {k: (q[k]["inchikey"], d[k], series[k]) for k in d}


def pair(levels):
    if not levels:
        return None
    high = max(levels)
    low = max([x for x in levels if 2 * x <= high], default=None)
    return (high, low) if low else None


def compare(tables, studies):
    for k in sorted(set.intersection(*(set(tables[d]) for d in studies))):
        info = [tables[d][k] for d in studies]
        assert len({v[0] for v in info}) == len({v[1]["name"] for v in info}) == 1
        common = set.intersection(*(set(v[2]) for v in info))
        peaks = [v[1]["free_peak_min_uM"] for v in info]
        cap = min(map(float, peaks)) if all(peaks) else None
        shared = {d for d in common if cap and d <= cap}
        selected = pair(shared)
        item = {
            "studies": "+".join(studies),
            "key": k,
            "name": info[0][1]["name"],
            "inchikey": info[0][0],
            "levels_shared": len(common),
            "pair_without_peak": int(bool(pair(common))),
            "lowest_peak": cap,
            "levels_in_range": len(shared),
            "high": selected[0] if selected else "",
            "low": selected[1] if selected else "",
        }
        for study in NAMES:
            record = {
                "high": "",
                "low": "",
                "result": "",
                "pg_result": "",
                "growth": "",
                "same_anchor": "",
                "same_pair": "",
            }
            if study in studies and selected:
                _, obs, signals = tables[study][k]
                a, b = [signals[v] for v in selected]
                primary = pair(
                    {x for x in signals if x <= float(obs["free_peak_min_uM"])}
                )
                record.update(
                    high=a["score"],
                    low=b["score"],
                    result=audit.decide(a, b),
                    pg_result=audit.decide(
                        dict(a, outcome=a["pg"]), dict(b, outcome=b["pg"])
                    ),
                    growth="clear"
                    if a["growth"] == b["growth"] == "clear"
                    else "warning"
                    if "warning" in {a["growth"], b["growth"]}
                    else "unknown",
                    same_anchor=int(a["anchor"] == b["anchor"])
                    if a["anchor"] and b["anchor"]
                    else "",
                    same_pair=int(primary == selected),
                )
            item.update({study + "_" + field: value for field, value in record.items()})
        yield item


def build(check):
    checks = []
    studies = {d: records(d, checks) for d in NAMES}
    write("sources.csv", checks, check)
    result = []
    for group in [*combinations(NAMES, 2), NAMES]:
        out = list(compare(studies, group))
        print(
            "+".join(group),
            len(out),
            sum(r["levels_shared"] > 0 for r in out),
            sum(r["pair_without_peak"] for r in out),
            sum(bool(r["high"]) for r in out),
        )
        result.extend(out)
    write("shared.csv", result, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    build(p.parse_args().check)
