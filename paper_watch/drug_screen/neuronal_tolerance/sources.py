"""Rebuild the six-endpoint snapshot from EPA's archived export and dose-response API."""

import argparse
import concurrent.futures
import hashlib
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
EXPORT = "https://clowder.edap-cluster.com/api/files/6a85a260e4b0731a36bd04cc/blob"
EXPORT_SHA = "1682ffcd99ee45ce10973ee0284ccb7b30f726573e2d8408e8df0c4f1d96a886"
API = "https://comptox.epa.gov/dashboard-api/"
DETAIL = "ccdapp2/assay-list-details/search/by-endpointname"
CURVE = "ccdapp1/bioactivity-data/search/findByDtxsidAndAssayComponentEndpointNameIn"
ASSAYS = {
    3069: "CCTE_Mundy_HCI_iCellGluta_NOG_NeuriteLength",
    3070: "CCTE_Mundy_HCI_iCellGluta_NOG_NeuronCount",
    3166: "CCTE_Mundy_HCI_iCellGABA_NOG_NeuriteLength",
    3167: "CCTE_Mundy_HCI_iCellGABA_NOG_NeuronCount",
    2545: "UKN5_HCS_SBAD2_neurite_outgrowth",
    2547: "UKN5_HCS_SBAD2_cell_viability",
}


def sha(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def cached_json(cache, stem, endpoint, params):
    path = cache / f"{stem}.json"
    if not path.exists():
        for attempt in range(4):
            try:
                response = requests.get(API + endpoint, params=params, timeout=60)
                response.raise_for_status()
                response.json()
                path.write_bytes(response.content)
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    return json.loads(path.read_bytes())


def load_workbooks(cache):
    archive = cache / "pubchem.zip"
    if not archive.exists():
        with requests.get(EXPORT, stream=True, timeout=120) as response:
            response.raise_for_status()
            with archive.open("wb") as out:
                for chunk in response.iter_content(1024 * 1024):
                    out.write(chunk)
    if sha(archive) != EXPORT_SHA:
        raise ValueError("EPA archived export changed")
    result = []
    hashes = {}
    with zipfile.ZipFile(archive) as z:
        for aeid, name in ASSAYS.items():
            files = [f for f in z.namelist() if f"_aeid{aeid}_" in f]
            if len(files) != 1:
                raise ValueError(f"Unexpected export entries for {name}")
            with z.open(files[0]) as f:
                hashes[files[0]] = hashlib.sha256(f.read()).hexdigest()
            with z.open(files[0]) as f:
                frame = (
                    pd.read_excel(f, sheet_name="Results", dtype=str).iloc[5:].copy()
                )
            frame["dtxsid"] = frame.PUBCHEM_ACTIVITY_URL.str.rsplit("/", n=1).str[-1]
            frame["aeid"] = aeid
            result.append(
                frame.rename(columns={"PUBCHEM_EXT_DATASOURCE_REGID": "sample"})
            )
    return pd.concat(result), hashes


def snapshot(cache, out):
    raw = cache / "sources"
    raw.mkdir(parents=True, exist_ok=True)
    archived, workbooks = load_workbooks(cache)
    identities = []
    for aeid, name in ASSAYS.items():
        data = cached_json(raw, aeid, DETAIL, {"name": name, "size": 1000})
        rows = data["_embedded"]["assayListDetails"]
        if (
            data["page"]["totalElements"] != len(rows)
            or data["page"]["totalPages"] != 1
        ):
            raise ValueError("Incomplete dashboard identity page")
        identities.extend(
            {
                k: r[k]
                for k in ("dtxsid", "preferredName", "casrn", "smiles", "inchiKey")
            }
            for r in rows
        )
    identities = pd.DataFrame(identities).drop_duplicates().sort_values("dtxsid")
    if identities.dtxsid.duplicated().any() or set(identities.dtxsid) != set(
        archived.dtxsid
    ):
        raise ValueError("Dashboard and archive chemical identities disagree")

    def fetch(dtxsid):
        response = cached_json(
            raw, dtxsid, CURVE, {"id": dtxsid, "assays": ",".join(ASSAYS.values())}
        )
        return response["_embedded"]["Bioactivity"]

    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for curves in pool.map(fetch, identities.dtxsid):
            for r in curves:
                fit = r["mc5Param"]
                concentrations = np.array(r["logcAgg"].split("|"), dtype=float)
                response = np.array(r["respAgg"].split("|"), dtype=float)
                if not (
                    len(response) == len(concentrations) == r["npts"]
                    and 0 < len(set(concentrations)) <= r["nconc"]
                    and np.all(np.isfinite(response))
                    and np.all(concentrations > 0)
                    and 0 < r["logcMin"] <= r["logcMax"]
                ):
                    raise ValueError(
                        f"Inconsistent dose-response series for {r['m4Id']}"
                    )
                records.append(
                    {
                        "aeid": r["aeid"],
                        "sample": r["sampleId"],
                        "dtxsid": r["dtxsid"],
                        "curve_id": r["m4Id"],
                        "model": r["modl"],
                        "flags": r["flag"],
                        "hit": fit.get("hitcall"),
                        "acc_uM": fit.get("acc"),
                        "ac50_uM": fit.get("ac50"),
                        "bmd_uM": fit.get("bmd"),
                        "top": fit.get("top"),
                        "cutoff": r["coff"],
                        "min_uM": r["logcMin"],
                        "max_uM": r["logcMax"],
                        "source_n_concentrations": r["nconc"],
                        "concentrations_uM": r["logcAgg"],
                        "normalized_responses_pct": r["respAgg"],
                    }
                )
    curves = pd.DataFrame(records).sort_values(["aeid", "sample"])
    check = curves.merge(
        archived,
        on=["aeid", "sample", "dtxsid"],
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    if not check._merge.eq("both").all():
        raise ValueError("Sample-level archive and dashboard coverage disagree")
    for col, public in (("hit", "HITC"), ("ac50_uM", "AC50"), ("bmd_uM", "BMD")):
        np.testing.assert_allclose(
            check[col],
            pd.to_numeric(check[public]),
            equal_nan=True,
            rtol=1e-8,
            atol=1e-9,
        )
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in (
        ("identity_snapshot.csv", identities),
        ("curve_snapshot.csv.gz", curves),
    ):
        path = out / name
        compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
        frame.to_csv(path, index=False, compression=compression)
    manifest = {
        "archive_url": EXPORT,
        "archive_sha256": EXPORT_SHA,
        "archived_workbook_sha256": workbooks,
        "dashboard_chemistry_endpoint": API + DETAIL,
        "dashboard_curves_endpoint": API + CURVE,
        "api_files_sha256": {p.name: sha(p) for p in sorted(raw.glob("*.json"))},
        "snapshot_sha256": {
            k: sha(out / k) for k in ("identity_snapshot.csv", "curve_snapshot.csv.gz")
        },
    }
    (out / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    snapshot(args.cache, args.output)
