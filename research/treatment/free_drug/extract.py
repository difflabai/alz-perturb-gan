"""Extract measured human fractions from the pinned httk 3.0.1 release."""

import argparse
import hashlib
from pathlib import Path

import rdata

DATA = "64d10585ddf3642042d053243299f0a2aec5bd0459fe57d5a7311e48f398d826"


def extract(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA:
        raise ValueError("Use the pinned Tables.RData")
    tables = rdata.read_rda(path)["chem.physical_and_invitro.data"]
    raw = tables["invitrotk"]
    group = raw[(raw.species == "Human") & (raw.parameter == "Funbound.plasma")]
    chem = tables["chemicals"][["chem_id", "DTXSID", "CASRN"]]
    group = group.merge(chem, left_on="chem_id_fk", right_on="chem_id", validate="1:1")
    group = group.merge(
        tables["refs"][["ref_id", "reference", "doi"]],
        left_on="ref_id_fk",
        right_on="ref_id",
        validate="m:1",
    )
    if (
        len(group) != 2165
        or group.DTXSID.nunique() != 2165
        or set(group.type) != {"measured"}
        or set(group.units) != {"unitless"}
    ):
        raise ValueError("Unexpected human binding data")
    return group[
        ["chem_id", "DTXSID", "CASRN", "value", "ref_id", "reference", "doi"]
    ].sort_values("DTXSID")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("folder", type=Path)
    opts = a.parse_args()
    data = extract(opts.folder / "Tables.RData")
    text = data.to_csv(index=False, lineterminator="\n")
    file = opts.folder / "human-fractions.csv"
    file.write_text(text)
    print(len(data), hashlib.sha256(text.encode()).hexdigest())
