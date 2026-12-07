"""Extract anonymous counts of paired balance and daily-function outcomes from EXDEM."""

import argparse
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
SOURCE_HASH = "048f3f325501114980f5c80e6f380138e80f7d0dda47e1cd2a8a360b0f288267"
ARMS = ("leisure", "exercise")
STRATA = ("below_15", "at_least_15")
THRESHOLDS = (1, 5, 8)


def archive(path, data, write):
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if write:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(content)
    elif path.read_text() != content:
        raise ValueError(f"{path.name} differs from its archive")


def integer(value, lower, upper):
    if math.isnan(value):  # SPSS system missing
        return None
    if (
        not isinstance(value, Real)
        or value != int(value)
        or not lower <= value <= upper
    ):
        raise ValueError("Invalid source scale or code")
    return int(value)


def measured(row, total, columns, maximum):
    reported = integer(row[total], 0, maximum)
    items = [integer(row[col], 0, maximum) for col in columns]
    if None in items:
        return None
    if sum(items) != reported:
        raise ValueError(f"Complete items disagree with {total}")
    return reported


def delta(base, post):
    if base is None or post is None:
        return None
    return post - base


def classification(value, threshold):
    return "unknown" if value is None else "yes" if value >= threshold else "no"


def source(path):
    import pyreadstat

    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_HASH:
        raise ValueError("EXDEM source hash differs")
    frame, _ = pyreadstat.read_sav(str(path))
    ids = [integer(i, 1, 10000) for i in frame["Løpenummer"]]
    if len(ids) != 170 or len(set(ids)) != len(ids) or None in ids:
        raise ValueError("Expected distinct randomized participants")
    order = sorted(
        ids, key=lambda i: hashlib.sha256(f"EXDEM-ADL-v1|{i}".encode()).digest()
    )
    training_ids = set(order[::2])

    def groups():
        return {
            f"{arm}/{s}": {"eligible": 0, "dead": 0, "changes": {}}
            for arm in ARMS
            for s in STRATA
        }

    development, validation = groups(), groups()
    clinical = {}
    for arm in ARMS:
        clinical[arm] = {
            "assigned": 0,
            "deaths": 0,
            "withdrawals": 0,
            "carried_forward_berg": 0,
            "missing_baseline_barthel": 0,
            "barthel_changes": {},
            "berg_changes": {},
            "pairs": {str(t): {} for t in THRESHOLDS},
        }
    for number, row in zip(ids, frame.to_dict("records"), strict=True):
        arm = ARMS[integer(row["Exercise_control"], 0, 1)]
        summary = clinical[arm]
        status = integer(row["frafall_kodet"], 0, 4)
        dead, withdrew = status == 4, status == 1
        adl0 = integer(row["Barthel_sumA"], 0, 20)
        adl1 = measured(
            row, "Barthel_sum_B", [f"Barthel_{i}_B" for i in range(1, 11)], 20
        )
        berg0 = measured(row, "BergsumA", [f"Berg{i}A" for i in range(1, 15)], 56)
        berg1 = measured(row, "BergSumB", [f"Berg{i}B" for i in range(1, 15)], 56)
        given = integer(row["BergSumB"], 0, 56)
        if given is not None and berg1 is None:
            if given != berg0:
                raise ValueError("Unverified follow-up balance total")
            summary["carried_forward_berg"] += 1
        if dead or withdrew:
            adl1, berg1 = None, None
        a, b = delta(adl0, adl1), delta(berg0, berg1)
        summary["assigned"] += 1
        summary["deaths"] += int(dead)
        summary["withdrawals"] += int(withdrew)
        summary["missing_baseline_barthel"] += int(adl0 is None)
        for key, value in (("barthel_changes", a), ("berg_changes", b)):
            if value is not None:
                hist = summary[key]
                hist[str(value)] = hist.get(str(value), 0) + 1
        for t in THRESHOLDS:
            # A recorded death precludes both patient goals.
            pair = "no/no" if dead else f"{classification(a, 0)}/{classification(b, t)}"
            pairs = summary["pairs"][str(t)]
            pairs[pair] = pairs.get(pair, 0) + 1
        if adl0 is None:
            continue
        sample = development if number in training_ids else validation
        cell = sample[f"{arm}/{STRATA[int(adl0 >= 15)]}"]
        cell["eligible"] += 1
        cell["dead"] += int(dead)
        if a is not None:
            hist = cell["changes"]
            hist[str(a)] = hist.get(str(a), 0) + 1
    if [clinical[a]["assigned"] for a in ARMS] != [83, 87]:
        raise ValueError("Unexpected trial allocation")
    return development, validation, clinical


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sav", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        path = args.sav
        if path is None:
            path = Path(tmp) / "exdem.sav"
            with urlopen(
                "https://ndownloader.figshare.com/files/1919887", timeout=30
            ) as response:
                path.write_bytes(response.read())
        for name, value in zip(
            ("development", "validation", "clinical"), source(path), strict=True
        ):
            archive(ROOT / f"{name}.json", value, args.write)
