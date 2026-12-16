"""Select comparisons without using exam values. Keep participant data in memory only."""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

HERE = Path(__file__).resolve().parent
SET = json.loads((HERE / "design.json").read_text())
STUDY = SET["study"]
KEYS = ["cycle", "SEQN"]
BASE = {
    "DEMO": "WTMEC2YR SDMVSTRA SDMVPSU RIDAGEYR RIAGENDR RIDRETH1 DMDEDUC2 INDFMPIR",
    "SMQ": "SMQ020 SMQ040",
    "BPQ": "BPQ020 BPQ080",
    "DIQ": "DIQ010",
    "MCQ": "MCQ010 MCQ160A MCQ160B MCQ160C MCQ160D MCQ160E MCQ160F MCQ160G MCQ160K MCQ220",
    "RXQ_RX": "RXDUSE RXDDRUG RXDDAYS RXDCOUNT RXQSEEN",
    "BMX": "BMXHT BMXBMI",
}
if STUDY == "copd":
    BASE["SMQ"] += " SMD030 SMD055 SMD057 SMD641 SMD650"
if STUDY == "osteo":
    BASE["OSQ"] = "OSQ060"
if STUDY == "alz":
    BASE["PFQ"] = "PFQ057"
EXAM_FIELDS = {
    "SPX": "SPXNSTAT SPXNFEV1 SPXNFVC SPXNQFVC SPXNQFV1 SPXBSTAT SPXBFEV1 SPXBFVC SPXBQFVC SPXBQFV1",
    "DXXFEM": "DXAFMRST DXXFMBCC DXXOFBMD DXXNKBMD",
    "CFQ": "CFDCCS CFDCSR CFDCST1 CFDCST2 CFDCST3 CFALANG",
}
MODULES = {**BASE, SET["exam"]: EXAM_FIELDS[SET["exam"]]}
GROUPS = pd.read_csv(HERE / "groups.csv", keep_default_na=False)
MEDICINES = pd.read_csv(
    HERE.parent / "plasma_review/current.csv", keep_default_na=False
)


def save(frame, name, write=False):
    content = frame.to_csv(
        index=False, lineterminator="\n", float_format="%.8g"
    ).encode()
    path = HERE / (name + ".csv")
    if write:
        path.write_bytes(content)
    elif not path.is_file() or path.read_bytes() != content:
        raise ValueError(f"Replay mismatch for {path.name}")


def read_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "cache",
        type=Path,
        help="Directory outside the repository for public NCHS XPT files",
    )
    p.add_argument(
        "--write",
        action="store_true",
        help="Regenerate tables instead of verifying them",
    )
    p.add_argument(
        "--download",
        action="store_true",
        help="Fetch absent XPT files subject to the NCHS data user agreement",
    )
    p.add_argument(
        "--second-reader",
        action="store_true",
        help="With verify.py only, compare the entire selection against pyreadstat",
    )
    args = p.parse_args()
    args.cache = args.cache.resolve()
    if args.cache.is_relative_to(HERE.parents[2]):
        raise ValueError("Keep raw data outside the repository.")
    return args


def sources(args):
    entries = []
    for cycle in SET["cycles"]:
        year = 2005 + 2 * (ord(cycle) - ord("D"))
        for name in MODULES:
            file = f"{name}_{cycle}.xpt"
            url = (
                f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{file}"
            )
            path = args.cache / file
            if args.download and not path.is_file():
                with urlopen(url, timeout=90) as handle:
                    data = handle.read()
                if not data.startswith(b"HEADER RECORD"):
                    raise ValueError(f"Not a transport file: {file}")
                args.cache.mkdir(mode=0o700, parents=True, exist_ok=True)
                with path.open("xb") as handle:
                    handle.write(data)
            entries.append(
                {
                    "file": file,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "download": url,
                    "codebook": url[:-3] + "htm",
                }
            )
    # A replay can never silently update the recorded source checksums.
    save(
        pd.DataFrame(entries),
        "sources",
        args.write and not (HERE / "sources.csv").exists(),
    )


def transport_zeros(f):
    # Some readers map an IBM-format XPORT zero to 2**-260.
    # No selected field uses measurements this small. Preserve true missing values.
    return f.replace(2.0**-260, 0.0)


def read_module(cache, name):
    cols = ["SEQN"] + MODULES[name].split()
    frames = []
    for cycle in SET["cycles"]:
        raw = (cache / f"{name}_{cycle}.xpt").read_bytes()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
            f = pd.read_sas(BytesIO(raw), format="xport", encoding="latin-1")
        f.columns = f.columns.str.upper()
        frames.append(transport_zeros(f[cols]).assign(cycle=cycle))
    frame = pd.concat(frames, ignore_index=True)
    if frame.SEQN.isna().any() or (name != "RXQ_RX" and frame.duplicated(KEYS).any()):
        raise ValueError(f"Invalid cycle and person keys in {name}")
    return frame


def cohorts(cache):
    people = read_module(cache, "DEMO")
    clusters = (
        people[["cycle", "SDMVSTRA", "SDMVPSU"]]
        .drop_duplicates()
        .sort_values(["cycle", "SDMVSTRA", "SDMVPSU"])
    )
    if (
        clusters.isna().any().any()
        or clusters.groupby(["cycle", "SDMVSTRA"]).size().min() < 2
    ):
        raise ValueError("Unexpected sampling structure")
    people = people[people.WTMEC2YR.gt(0) & people.RIDAGEYR.ge(SET["age"])].copy()
    people["weight"] = people.WTMEC2YR / len(SET["cycles"])
    people["age"] = people.RIDAGEYR.clip(upper=80)
    for name in BASE:
        if name not in {"RXQ_RX", "DEMO"}:
            people = people.merge(
                read_module(cache, name), how="left", on=KEYS, validate="1:1"
            )
    if STUDY == "copd":
        people = people[
            people.SMQ020.eq(1) & people.SMQ040.isin([1, 2, 3]) & people.RIDAGEYR.le(79)
        ]
    rx = read_module(cache, "RXQ_RX")
    rx = rx.loc[rx.RXDUSE.eq(1)].copy()
    rx["drug"] = rx.RXDDRUG.str.lower().str.strip()
    return people, rx, clusters


def grouped(people, rx, groups=GROUPS):
    # A combination or a second prescription in the group disqualifies a user
    # before applying duration or name criteria, even if only one row is eligible.
    parts = rx.drug.str.split(";").explode().str.strip()
    masks = {}
    for r in groups.itertuples():
        names = set((r.reference + " " + r.others + " " + r.extra_exclusions).split())
        names = {n.replace("_", " ") for n in names}
        mask = rx.index.isin(parts[parts.isin(names)].index)
        rows = rx.loc[mask]
        people = people.merge(
            rows[KEYS].drop_duplicates().assign(**{"uses_" + r.group: 1.0}),
            on=KEYS,
            how="left",
            validate="1:1",
        )
        people["uses_" + r.group] = people["uses_" + r.group].fillna(0.0)
        masks[r.group] = rows
    for r in groups.itertuples():
        rows = masks[r.group]
        rows = rows[
            ~rows.duplicated(KEYS, keep=False)
            & rows.RXDDAYS.between(180, 36500)
            & rows.drug.isin([r.reference, *r.others.split()])
        ]
        v = people.merge(rows, on=KEYS, validate="1:1")
        if r.restriction == "women_bone":
            if STUDY != "osteo":
                continue
            v = v[v.RIAGENDR.eq(2) & v.OSQ060.eq(1)]
        elif r.restriction != "all":
            key = {
                "diabetes": "DIQ010",
                "cholesterol": "BPQ080",
                "pressure": "BPQ020",
                "arthritis": "MCQ160A",
            }[r.restriction]
            v = v[v[key].eq(1)]
        yield r, v


def safe(n):
    return str(int(n)) if n >= 10 else "<10"


def pairs(people, rx):
    gaps = set(MEDICINES.loc[MEDICINES.gap.ne(""), "name"])
    rows = []
    users = {}
    for r, f in grouped(people, rx):
        for first in r.others.split():
            if not {first, r.reference} & gaps:
                continue
            a = f.drug.eq(first)
            b = f.drug.eq(r.reference)
            ok = min(a.sum(), b.sum()) >= 50
            rows.append(
                {
                    "group": r.group,
                    "first": first,
                    "second": r.reference,
                    "primary": int(first == SET["primary"]),
                    "first_users": safe(a.sum()),
                    "second_users": safe(b.sum()),
                    "selected": int(ok),
                }
            )
            if ok:
                users[first] = f.loc[a | b].copy().assign(first=a[a | b].astype(int))
    selected = pd.DataFrame(rows)
    assert selected.primary.sum() == 1 and not selected["first"].duplicated().any()
    return selected, users


def metadata():
    args = read_args()
    sources(args)
    roster, rx, _ = cohorts(args.cache)
    selected, _ = pairs(roster, rx)
    save(selected, "pairs", args.write)
    print(
        f"{STUDY}: {selected.selected.sum()} of {len(selected)} comparisons had 50 users on each side."
    )


if __name__ == "__main__":
    metadata()
