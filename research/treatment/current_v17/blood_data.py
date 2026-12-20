"""Read GEO blood series in archive order. Fit no cross-person scaling here."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import context_data as cd
from blood_vehicle import B, external, vehicle

STUDY = cd.D
TRAIN = {"copd": (324136,), "osteo": (56815,), "alz": (63060, 63061)}[STUDY]
TEST = {"copd": (42057,), "osteo": (56814, 7158, 62402), "alz": (282742,)}[STUDY]
EVAL = TEST[0]
PLATFORM = {
    324136: 11532,
    42057: 570,
    56815: 96,
    56814: 5175,
    7158: 570,
    62402: 5175,
    63060: 6947,
    63061: 10558,
}
N = {
    324136: 628,
    42057: 136,
    56815: 80,
    56814: 73,
    7158: 26,
    62402: 10,
    63060: 329,
    63061: 388,
    282742: 116,
}
NTRAIN = {324136: (28, 438), 56815: (20, 20), 63060: (104, 145), 63061: (134, 139)}
SEED = 20261221
RNA = 282742
HGNC = "hgnc_complete_set.txt"
GLOBAL = "decoders/tahoe/mean_delta_global.json"
PLANS = {
    "osteo": "8b21bf65ca14fc12a9f649fcf7abfb0be1093f7b",
    "alz": "da6b2b53e4d0c840757b3cf52d14330294c2e048",
    "copd": "d3a47f90e0b0b93a349ac2298878dd20a09711e8",
}
SAMPLES = (*TRAIN, *TEST)


def publish(name, value, check=False):
    cd.publish(B / name, value, check)


def archive(n):
    return f"GSE{n}_series_matrix.txt.gz"


def annotation(n):
    return f"GPL{n}" + (".table" if n == 5175 else ".annot.gz")


def rnaseq(tpm):
    return "GSE282742_" + ("TPM" if tpm else "Expected_count") + ".txt.gz"


def sources(g, gemma):
    names = [HGNC, *map(archive, SAMPLES)]
    if RNA in TEST:
        names.extend([rnaseq(False), rnaseq(True)])
    names.extend(
        annotation(i) for i in sorted({PLATFORM[n] for n in SAMPLES if n != RNA})
    )
    return {**{p: cd.stamp(g / p) for p in names}, GLOBAL: cd.stamp(gemma / GLOBAL)}


def records(stream):
    entries = {}
    for row in csv.reader(stream, delimiter="\t"):
        if not row:
            continue
        key = row[0]
        if key == "!series_matrix_table_begin":
            break
        if key.startswith("!Sample_"):
            entries.setdefault(key[8:], []).append(row[1:])
    else:
        raise ValueError("Series has no table")
    items = []
    for fields in zip(*entries["characteristics_ch1"], strict=True):
        obs = {}
        for val in fields:
            if ": " not in val:
                continue
            k, v = val.split(": ", 1)
            if k in obs:
                raise ValueError("Repeated characteristic")
            obs[k] = v
        items.append(obs)
    frame = pd.DataFrame(items, index=entries["geo_accession"][0])
    frame["title"] = entries["title"][0]
    if not frame.index.is_unique:
        raise ValueError("Repeated array")
    return frame


def metadata(g, n):
    with gzip.open(g / archive(n), "rt") as f:
        return records(f)


def dictionaries(g):
    table = pd.read_csv(g / HGNC, sep="\t", dtype=str, keep_default_na=False)
    if not table.status.eq("Approved").all():
        raise ValueError("Non-approved symbol")
    table["human"] = table.symbol.str.upper()

    def unique(k):
        ok = (
            table[k].ne("")
            & ~table[k].duplicated(keep=False)
            & ~table.human.duplicated(keep=False)
        )
        return table[ok].set_index(k, drop=False).human.to_dict()

    return unique("entrez_id"), unique("ensembl_gene_id"), unique("human")


def assignment(number, name, ids, symbols):
    # Prefer a single stable ID. Do not split multi-gene assignments.
    number, name = number.strip(), name.strip().upper()
    if number.isnumeric():
        return ids.get(number)
    if number in ("", "---", "NA", "-"):
        return symbols.get(name)
    return None


def exon(text, ids, symbols):
    matches = set()
    for token in text.split(" /// "):
        fields = token.split(" // ")
        if len(fields) != 5:
            return None
        matches.add(assignment(fields[4], fields[1], ids, symbols))
    return next(iter(matches)) if len(matches) == 1 else None


def array_map(g, n, lookup):
    ids, _, symbols = lookup
    f = g / annotation(PLATFORM[n])
    if PLATFORM[n] == 5175:
        t = pd.read_csv(
            f,
            sep="\t",
            dtype=str,
            keep_default_na=False,
            quoting=csv.QUOTE_NONE,
            usecols=["ID", "gene_assignment"],
        )
        names = t.gene_assignment.map(lambda item: exon(item, ids, symbols))
    else:
        with gzip.open(f, "rt") as s:
            for line in s:
                if line.strip() == "!platform_table_begin":
                    break
            t = pd.read_csv(
                s,
                sep="\t",
                dtype=str,
                keep_default_na=False,
                quoting=csv.QUOTE_NONE,
                comment="!",
                usecols=["ID", "Gene ID", "Gene symbol"],
            )
        names = pd.Series(
            [
                assignment(i, j, ids, symbols)
                for i, j in zip(t["Gene ID"], t["Gene symbol"], strict=True)
            ]
        )
    names.index = t.ID
    if not names.index.is_unique:
        raise ValueError("Repeated probe")
    return names.dropna()


def series(g, n, lookup, *, tpm=False):
    with gzip.open(g / archive(n), "rt") as f:
        obs = records(f)
        if len(obs) != N[n]:
            raise ValueError("Wrong study size")
        if n == RNA:
            x = pd.read_csv(
                g / rnaseq(tpm), sep="\t", index_col=0, float_precision="round_trip"
            )
            columns = obs.title.str.split(":").str[0]
            if (
                set(columns) != set(x.columns)
                or not columns.is_unique
                or (x.values < 0).any()
            ):
                raise ValueError("Sequencing samples")
            x = x.loc[:, columns]
            x.columns = obs.index
            if not tpm:
                x = x.div(x.sum(0)) * 1e6
            x = np.log1p(x)
            mapping = pd.Series(x.index.map(lookup[1]), index=x.index).dropna()
        else:
            x = pd.read_csv(
                f,
                sep="\t",
                comment="!",
                index_col=0,
                low_memory=False,
                float_precision="round_trip",
            )
            if n == 7158:
                x = np.log2(x.clip(lower=1))
            mapping = array_map(g, n, lookup)
    x.index = x.index.astype(str)
    if not x.columns.equals(obs.index) or not x.index.is_unique:
        raise ValueError("Unexpected sample order or duplicate feature")
    genes = mapping.reindex(x.index).dropna()
    clean = x.loc[genes.index].groupby(genes, sort=True).mean().T
    if not np.isfinite(clean.values).all():
        raise ValueError("Missing expression")
    log = {
        "series": n,
        "arrays": len(obs),
        "probes": len(x),
        "mapped": len(genes),
        "genes": clean.shape[1],
        "scale": "TPM" if tpm else "primary",
    }
    return clean, obs, log


def training(n, meta):
    if n == 324136:
        group = meta["subject group"]
        keep = (
            meta["current smoker"].eq("No")
            & meta["sex qc flag"].isna()
            & group.isin(["COPD Subjects", "Smoker Controls"])
        )
        y = group.eq("COPD Subjects")
    elif n == 56815:
        keep = meta.state.eq("postmenopausal") & meta["bone mineral density"].isin(
            ["low BMD", "high BMD"]
        )
        y = meta["bone mineral density"].eq("low BMD")
    elif n in (63060, 63061):
        keep = meta.status.isin(["AD", "CTL"])
        y = meta.status.eq("AD")
    else:
        raise ValueError("Reserved study")
    selected = y[keep].astype(int)
    if tuple(np.bincount(selected)) != NTRAIN[n]:
        raise ValueError("Incorrect training groups")
    return selected


def cache(folder):
    return external(folder) / STUDY


def file(folder, n, tpm=False):
    return cache(folder) / (f"{n}" + ("-tpm" if tpm else "") + ".npz")


def rank(x):
    return rankdata(np.asarray(x, dtype=float), axis=1, method="average") / x.shape[1]


def extract(g, folder, gemma, check=False):
    cd.frozen()
    files = sources(g, gemma)
    lookup = dictionaries(g)
    records_out = []
    packed = {}
    cache(folder).mkdir(exist_ok=True, mode=0o700)
    for n in SAMPLES:
        for tpm in (False, True) if n == RNA else (False,):
            data, meta, log = series(g, n, lookup, tpm=tpm)
            packed[n, tpm] = (data, meta)
            records_out.append(log)
            print(log, flush=True)
    panel = set(vehicle(folder).columns) & set(json.loads((gemma / GLOBAL).read_text()))
    for q in ["profiles", "differences"]:
        panel &= set(cd.read(cd.OUT / f"{q}.csv.gz").gene)
    for n in (*TRAIN, EVAL):
        panel &= set(packed[n, False][0].columns)
    genes = sorted(panel)
    if len(genes) < 3000:
        raise ValueError("Insufficient common genes")
    for (n, tpm), (data, meta) in packed.items():
        common = [k for k in genes if k in data]
        if (n in (*TRAIN, EVAL) and common != genes) or not common:
            raise ValueError("Panel changed")
        y = training(n, meta) if n in TRAIN else None
        values = data.loc[y.index, common] if y is not None else data.loc[:, common]
        payload = {
            "x": rank(values),
            "genes": np.array(common),
            "ids": values.index.to_numpy(str),
        }
        if y is not None:
            payload["y"] = y.to_numpy(int)
        path = file(folder, n, tpm)
        if path.exists() and check:
            with np.load(path, allow_pickle=False) as prev:
                for k, t in payload.items():
                    np.testing.assert_array_equal(t, prev[k])
        else:
            np.savez_compressed(path, **payload)
    publish(
        "data.json",
        {
            "plan": PLANS[STUDY],
            "sources": files,
            "studies": records_out,
            "genes": len(genes),
            "disease": STUDY,
        },
        check,
    )
    publish("genes.csv.gz", pd.DataFrame({"gene": genes}), check)
    print(STUDY, len(genes), "genes", flush=True)


def load_training(folder, n):
    if n not in TRAIN:
        raise ValueError("Not a training cohort")
    with np.load(file(folder, n), allow_pickle=False) as z:
        genes = cd.read(B / "genes.csv.gz").gene.to_numpy(str)
        np.testing.assert_array_equal(genes, z["genes"])
        y, x = z["y"], z["x"]
        if (
            tuple(np.bincount(y)) != NTRAIN[n]
            or x.shape != (len(y), len(genes))
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid training cache")
        return x, y, genes


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("raw", type=Path)
    a.add_argument("folder", type=Path)
    a.add_argument("gemma", type=Path)
    a.add_argument("--check", action="store_true")
    p = a.parse_args()
    extract(p.raw, p.folder, p.gemma, p.check)
