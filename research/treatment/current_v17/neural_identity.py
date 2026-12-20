"""Review identity without taking an alternative stereoisomer as an exact match."""

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

import neural_rank as r


def lookup(db, signals):
    conn = sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        if conn.execute(
            "SELECT COUNT(*) FROM version WHERE name='ChEMBL_37'"
        ).fetchone() != (1,):
            raise ValueError("Use the registered ChEMBL 37 release")
        linked = []
        for v in signals.sort_values("id").itertuples():
            stem = v.key[:14]
            x = conn.execute(
                """SELECT m.chembl_id,m.pref_name,m.max_phase,c.standard_inchi_key,p.mw_freebase
                                FROM compound_structures c JOIN molecule_dictionary m USING (molregno)
                                LEFT JOIN compound_properties p USING (molregno)
                                WHERE c.standard_inchi_key >= ? AND c.standard_inchi_key < ?
                                ORDER BY m.chembl_id""",
                (stem + "-", stem + "."),
            ).fetchall()
            if not x:
                raise ValueError("Unmatched compound")
            for code, name, phase, key, mass in x:
                if key[:14] != stem:
                    raise ValueError("Wrong connectivity")
                linked.append(
                    {
                        "id": v.id,
                        "label": v.name,
                        "hms_key": v.key,
                        "chembl_id": code,
                        "chembl_name": name,
                        "max_phase": phase,
                        "chembl_key": key,
                        "exact": v.key == key,
                        "molecular_weight": mass,
                    }
                )
    finally:
        conn.close()
    return pd.DataFrame(linked)


def reviewed(check, db=None):
    x = r.read(r.NQ / "repeats.csv")
    s = x[x.every]
    fname = r.NQ / "identities.csv"
    if db is not None:
        r.publish(fname, lookup(db, s), check)
    z = r.read(fname)
    if (
        not z.exact.equals(z.hms_key.eq(z.chembl_key))
        or set(z.id) != set(s.id)
        or not z.hms_key.str[:14].eq(z.chembl_key.str[:14]).all()
    ):
        raise ValueError("Identity disagreement")
    if set(z.loc[z.exact, "label"]) != set(s.name) - {"neratinib"}:
        raise ValueError("Wrong exact links")
    exact = z[z.exact].set_index("label", verify_integrity=True)
    if (
        exact.loc["y-27632", "chembl_name"]
        or not z[z.chembl_name.eq("Y-27632")].exact.eq(False).all()
    ):
        raise ValueError("Unspecified Y-27632")

    def mass(code):
        return float(z[z.chembl_id.eq(code)].molecular_weight.item())

    # Keep patient-specific matrices and limits separate.
    cases = [
        (
            "dactolisib",
            "CHEMBL1879463",
            "tumor study plasma, mean peak for the 800 mg cohort",
            "mean",
            243.0,
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC5447332/",
        ),
        (
            "neratinib",
            "CHEMBL180022",
            "three surgical cerebrospinal fluid samples",
            "below",
            1.5,
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC7035200/",
        ),
    ]
    records = []
    for name, code, medium, how, level, url in cases:
        est = level / mass(code)
        records.append(
            {
                "label": name,
                "material": code,
                "exact_key": bool(z.loc[z.chembl_id.eq(code), "exact"].item()),
                "source": url,
                "sample": medium,
                "statistic": how,
                "ng_per_ml": level,
                "molecular_weight": mass(code),
                "uM": est,
                "nominal_1_over_reading": 1 / est,
                "nominal_10_over_reading": 10 / est,
            }
        )
    table = pd.DataFrame(records)
    r.publish(r.NQ / "exposures.csv", table, check)
    print(
        len(z),
        "possible registry links,",
        len(exact),
        "exact keys",
        len(records),
        "exposure calculations",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("db", type=Path, nargs="?")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.db is None and not a.check:
        p.error("Give a database path")
    reviewed(a.check, a.db)
