"""Check the six-hour lead in independent neuron cultures (GSE115205)."""

import argparse
import csv
import gzip

import pandas as pd

from donor_io import CACHE, cutoff, save, sha, validate, verified
from measure import axis, opposition

SOURCE = "GSE115205_normalizedFPKM_SAHA_iPSC_Neurons.txt.gz"
SAMPLE = "GSE115205_metaData_SampleSheet_SAHA_iPSC_Neurons.txt.gz"
META = "GSE115205_series_matrix.txt.gz"
FILES = {
    SOURCE: "56a32a0724126ae3b195f80147592ed6e74c66c05cc65036233c93d089abf8e7",
    META: "f80633e557fc32110acb5d8f6fe8e1329cc77032beb706b7b3ac058a16587730",
    SAMPLE: "c07dfdb01d16fe109890bafebb38d74cc7264281a31ad717a2cb38e6cbc9613a",
}
DOSE = {"DMSO": 0.0, "500nM_SAHA": 0.5, "1uM_SAHA": 1.0, "2.5uM SAHA": 2.5}


def load():
    for f, h in FILES.items():
        if sha(CACHE / f) != h:
            raise ValueError(f)
    m = pd.read_csv(CACHE / SAMPLE, sep="\t", index_col="SampleName")
    m = m.rename(columns={"culture.order": "batch", "Label": "line"})
    m["level"] = m.treatment.str.strip().map(DOSE)
    if (
        len(m) != 36
        or not m.index.is_unique
        or m.level.isna().any()
        or m.line.nunique() != 2
        or m.duplicated(["line", "batch", "level"]).any()
    ):
        raise ValueError("unpaired")
    with gzip.open(CACHE / META, "rt") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if not row:
                continue
            if row[0] == "!Sample_title":
                assert m.index.tolist() == [v.split(":")[0] for v in row[1:]]
            if row[0] == "!Sample_geo_accession":
                m["id"] = row[1:]
            if row[0] == "!Sample_characteristics_ch1":
                values = [v.split(": ", 1)[1].strip() for v in row[1:]]
                if row[1].startswith("batch: "):
                    assert values == m.batch.tolist()
                if row[1].startswith("diagnosis/patient: "):
                    assert values == m.line.tolist()
                if row[1].startswith("saha dose: "):
                    assert values == m.treatment.str.strip().tolist()
    x = pd.read_csv(
        CACHE / SOURCE, sep="\t", index_col="EnsemblID", float_precision="round_trip"
    )
    g = pd.read_csv(verified("geneinfo_beta.txt"), sep="\t")
    g = g[g.feature_space == "landmark"].set_index("ensembl_id").gene_symbol
    if not x.columns.equals(m.index) or not x.index.is_unique or not g.index.is_unique:
        raise ValueError("crosswalk")
    ids = g.index.intersection(x.index)
    if len(ids) != 952:
        raise ValueError("overlap")
    return m, x.loc[ids].T, axis(g.loc[ids].values)


def rank_delta(y, contrast):
    # Rank only the shared landmarks, after computing the paired change.
    ok = contrast.notna().to_numpy()
    v = pd.DataFrame(y[:, ok]).rank(axis=1).to_numpy()
    return opposition(v, contrast[ok].rank().to_numpy())


def run(check):
    validate()
    m, x, a = load()
    treated = m[m.level > 0].copy()
    vehicle = m[m.level == 0].reset_index().set_index(["line", "batch"])
    pairs = vehicle.loc[pd.MultiIndex.from_frame(treated[["line", "batch"]])]
    if not vehicle.index.is_unique or len(pairs) != 26 or len(vehicle) != 10:
        raise ValueError("pairing")
    delta = x.loc[treated.index].to_numpy() - x.loc[pairs.SampleName].to_numpy()
    p = treated[["id", "line", "batch", "level"]].reset_index()
    p["vehicle"] = pairs.id.to_numpy()
    p["control"] = pairs.SampleName.to_numpy()
    for label, k in [("direct", "direct"), ("particle", "separate")]:
        p[label] = opposition(delta, a[k])
        p[label + "_rank"] = rank_delta(delta, a[k])
    if p.isna().any().any():
        raise ValueError("incomplete")
    p["genes"] = a.direct.notna().sum()
    p["above"] = p.direct > cutoff()
    p["pg_above"] = p.particle > cutoff()
    result = []
    for (name, level), s in p.groupby(["line", "level"]):
        avg = delta[s.index].mean(axis=0, keepdims=True)
        result.append(
            {
                "line": name,
                "level": level,
                "pairs": len(s),
                "positive": int(s.direct.gt(0).sum()),
                "above": int(s.above.sum()),
                "pg_positive": int(s.particle.gt(0).sum()),
                "pg_above": int(s.pg_above.sum()),
                "median": s.direct.median(),
                "pg_median": s.particle.median(),
                "mean_profile": opposition(avg, a.direct)[0],
                "pg_mean_profile": opposition(avg, a.separate)[0],
                "rank_positive": int(s.direct_rank.gt(0).sum()),
                "rank_median": s.direct_rank.median(),
                "pg_rank_median": s.particle_rank.median(),
            }
        )
    out = pd.DataFrame(result)
    save("neuron_pairs.csv", p, check)
    save("neurons.csv", out, check)
    print(out.iloc[:, :9].round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    run(not ap.parse_args().write)
