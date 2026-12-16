"""Match exact registered structures to mechanism and binding measurements in ChEMBL 37."""

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from common import STUDY, dump, identities, read

DOWN = {"INHIBITOR", "BLOCKER", "ANTAGONIST"}
UP = {"ACTIVATOR", "AGONIST"}


def direction(action):
    return -1 if action in DOWN else 1 if action in UP else 0


def open_db(f):
    db = sqlite3.connect(f.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    db.execute("pragma mmap_size=4294967296")
    if not db.execute("select 1 from version where name='ChEMBL_37'").fetchone():
        raise ValueError("ChEMBL version")
    return db


def materials(db, roster):
    rows = {}
    for r in roster.itertuples():
        if r.identity != "exact parent":
            continue
        exact = list(
            db.execute(
                """select m.molregno from molecule_dictionary m
  join compound_structures s on s.molregno=m.molregno
  join molecule_hierarchy h on m.molregno=h.molregno
  where m.chembl_id=? and s.standard_inchi_key=? and m.molregno=h.parent_molregno""",
                (r.registered, r.inchikey),
            )
        )
        if len(exact) != 1:
            raise ValueError("structure " + r.key)
        forms = {}
        for sub, code in db.execute(
            """select h.molregno,d.chembl_id from molecule_hierarchy h
  join molecule_dictionary d on d.molregno=h.molregno where h.parent_molregno=?""",
            exact[0],
        ):
            if sub in rows:
                raise ValueError("duplicate form")
            forms[sub] = code
            rows[sub] = (r.key, r.registered, code)
        if set(forms.values()) != set(r.forms.split("|")):
            raise ValueError("form mixup")
    return rows


def targets(db):
    info = {}
    for (
        t,
        code,
        name,
        protein,
        gene,
    ) in db.execute("""select d.tid,d.chembl_id,d.pref_name,c.accession,s.component_synonym from target_dictionary d
 join target_components p on d.tid=p.tid
 join component_sequences c on p.component_id=c.component_id
 left join component_synonyms s on c.component_id=s.component_id and s.syn_type='GENE_SYMBOL'
 where c.tax_id=9606 and d.tax_id=9606 and d.target_type='SINGLE PROTEIN' order by d.tid, c.accession,s.component_synonym"""):
        info.setdefault(t, []).append((code, name, protein, gene))
    out = {}
    for t, ls in info.items():
        code, name, protein, gene = ls[0]
        g = str(gene) if len(ls) == 1 and gene else ""
        out[t] = (
            code,
            g,
            name,
            protein if len(ls) == 1 else "",
            "|".join(sorted({k[3] for k in ls if k[3]})),
        )
    return out


def mechanisms(db, forms, tgs):
    actions = []
    for sub, tid, mec, action, variant in db.execute(
        """select molregno,tid,mec_id,action_type,variant_id from drug_mechanism where direct_interaction=1 order by mec_id"""
    ):
        if sub not in forms or tid not in tgs:
            continue
        key, reg, form = forms[sub]
        code, gene, name, accession, choices = tgs[tid]
        use = direction(action)
        why = (
            "variant"
            if variant is not None
            else "ambiguous identifier"
            if not gene
            else "other action"
            if not use
            else "directional"
        )
        actions.append(
            {
                "key": key,
                "registered": reg,
                "form": form,
                "mechanism": mec,
                "target": code,
                "protein": accession,
                "label": name,
                "gene": gene,
                "symbols": choices,
                "action": action,
                "sign": use if why == "directional" else 0,
                "reason": why,
            }
        )
    a = pd.DataFrame(actions).sort_values(
        ["key", "target", "mechanism"], ignore_index=True
    )
    mixed = a.groupby(["key", "gene"]).sign.transform(
        lambda t: 1 in set(t) and -1 in set(t)
    )
    a.loc[mixed & a.sign.ne(0), "reason"] = "mixed"
    a.loc[mixed, "sign"] = 0
    return a


EXACT = """select a.activity_id,q.chembl_id,q.tid,d.chembl_id,a.standard_type,a.standard_value
 from activities a indexed by fk_act_molregno
 join assays q on a.assay_id=q.assay_id join docs d on d.doc_id=a.doc_id
 where a.molregno=? and q.assay_type='B' and q.confidence_score=9 and q.relationship_type='D'
 and a.standard_type in ('Ki','Kd','IC50') and a.standard_units='nM'
 and a.standard_relation='=' and a.standard_flag=1 and a.standard_value>0 and a.standard_upper_value is null
 and q.variant_id is null and a.potential_duplicate=0 and a.data_validity_comment is null
 order by a.activity_id"""


def activities(db, forms, tgs, actions):
    pair = set(zip(actions.key, actions.target))
    linked = []
    cover = []
    for sub, (key, reg, form) in sorted(forms.items()):
        for act, assay, t, doc, kind, v in db.execute(EXACT, (sub,)):
            if t not in tgs:
                continue
            tg, gene, _, _, _ = tgs[t]
            cover.append((key, tg, kind, doc))
            if (key, tg) not in pair:
                continue
            linked.append(
                {
                    "key": key,
                    "registered": reg,
                    "form": form,
                    "target": tg,
                    "gene": gene,
                    "kind": kind,
                    "document": doc,
                    "assay": assay,
                    "activity": act,
                    "nM": float(v),
                }
            )
    raw = pd.DataFrame(linked).sort_values(
        ["key", "target", "kind", "document", "activity"], ignore_index=True
    )
    if raw.activity.duplicated().any() or not np.isfinite(raw.nM).all():
        raise ValueError("activity ID")
    all_links = pd.DataFrame(cover, columns=["key", "target", "kind", "document"])
    counts = all_links.groupby("key", as_index=False).agg(
        all_proteins=("target", "nunique"),
        all_readings=("kind", "size"),
        all_documents=("document", "nunique"),
    )
    return raw, counts


def peaks():
    a = read(
        "../parent_levels/current.csv",
        usecols=["key", "free_peak_min_uM", "free_peak_max_uM"],
    )
    b = read("../active_parent/decisions.csv", usecols=["key", "min_free", "max_free"])
    z = a.merge(b, on="key", how="left", validate="1:1")
    z["revised"] = z.key.isin(b.key)
    for k in ["min", "max"]:
        z[k + "_uM"] = z[k + "_free"].where(z.revised, z["free_peak_" + k + "_uM"])
    return z[["key", "min_uM", "max_uM", "revised"]]


def summarize(raw):
    w = ["key", "target", "kind"]
    doc = raw.groupby([*w, "document"], as_index=False).agg(
        value=("nM", "median"), n=("nM", "size")
    )
    b = doc.groupby(w, as_index=False).agg(
        documents=("document", "size"),
        observations=("n", "sum"),
        median_nM=("value", "median"),
        min_nM=("value", "min"),
        max_nM=("value", "max"),
    )
    b = b.merge(peaks(), on="key", how="left", validate="m:1")
    for k in ["min", "max"]:
        x = 1000 * b[k + "_uM"]
        b[k + "_meets_median"] = x.ge(b.median_nM).astype(int).where(x.notna())
        b[k + "_meets_all"] = x.ge(b.max_nM).astype(int).where(x.notna())
    b["spread10"] = (b.max_nM >= b.min_nM * 10).astype(int)
    return b


def run(path, check):
    db = open_db(path)
    r = identities()
    forms = materials(db, r)
    tg = targets(db)
    act = mechanisms(db, forms, tg)
    raw, coverage = activities(db, forms, tg, act)
    db.close()
    b = summarize(raw)
    for name, x in [
        ("mechanisms.csv", act),
        ("measures.csv.gz", raw),
        ("all_binding.csv", coverage),
        ("potency.csv", b),
    ]:
        dump(name, x, check)
    print(
        STUDY,
        len(r),
        len(forms),
        act.key.nunique(),
        act[act.sign != 0].key.nunique(),
        len(raw),
        len(b),
        b.key.nunique(),
        len(coverage),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("database", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    run(a.database, not a.write)
