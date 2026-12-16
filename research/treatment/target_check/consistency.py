"""Report overlaps without treating a binding number as drug activity in people."""

import argparse
from pathlib import Path

import pandas as pd

from binding import open_db, peaks, summarize
from common import STUDY, dump, identities, read

KEY = ["key", "target", "kind"]


def documents(db, ids):
    info = []
    for doc in sorted(set(ids)):
        r = db.execute(
            """select doc_type,doi,pubmed_id,year,patent_id,src_id from docs where chembl_id=?""",
            (doc,),
        ).fetchone()
        if not r:
            raise ValueError("no document")
        typ, doi, pmid, year, patent, src = r
        link = f"https://www.ebi.ac.uk/chembl/explore/document/{doc}"
        if pmid:
            link = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        elif doi:
            link = f"https://doi.org/{doi}"
        info.append(
            {
                "document": doc,
                "type": typ,
                "year": str(year or ""),
                "doi": doi,
                "pmid": str(pmid or ""),
                "patent": patent,
                "source": src,
                "url": link,
            }
        )
    return pd.DataFrame(info)


def selected(a):
    return a[
        a.kind.ne("IC50") & a.documents.ge(2) & a.spread10.eq(0) & a.min_meets_all.eq(1)
    ]


def compare(b, links):
    d = links[links.sign.ne(0)][["key", "target", "gene", "sign"]].drop_duplicates()
    if d.duplicated(["key", "target"]).any():
        raise ValueError("inconsistent direction")
    w = b.merge(d, on=["key", "target"], validate="m:1")
    return w


def sensitivity(a, all_b, links, raw):
    types = all_b[all_b.kind.ne("IC50")]
    directional = compare(types, links)
    direct = compare(all_b, links)
    repeats = types[types.documents.ge(2)]
    use = directional[directional.documents.ge(2)]
    subset = {}
    for name, sel in [
        ("publication", raw.type.eq("PUBLICATION")),
        ("parent", raw.form.eq(raw.registered)),
    ]:
        part = compare(summarize(raw[sel]), links)
        subset[name] = selected(part)
    groups = {
        "any_binding": set(a.key),
        "mechanism": set(links.key),
        "directional": set(links.key[links.sign.ne(0)]),
        "same_protein": set(all_b.key),
        "binding": set(types.key),
        "multiple": set(repeats.key),
        "disagreed": set(repeats.key[repeats.spread10.eq(1)]),
        "consistent": set(repeats.key[repeats.spread10.eq(0)]),
        "meets_median": set(types.key[types.min_meets_median.eq(1)]),
        "meets_all": set(repeats.key[repeats.min_meets_all.eq(1)]),
        "stable": set(selected(all_b).key),
        "has_signed_binding": set(directional.key),
        "single_ok": set(
            directional.key[
                directional.min_meets_all.eq(1) & directional.spread10.eq(0)
            ]
        ),
        "directional_all": set(use.key[use.min_meets_all.eq(1)]),
        "directional_multiple": set(use.key),
        "directional_stable": set(selected(direct).key),
        "publications": set(subset["publication"].key),
        "parent_only": set(subset["parent"].key),
        "all_checks": set(
            selected(direct)
            .merge(subset["publication"][KEY], on=KEY)
            .merge(subset["parent"][KEY], on=KEY)
            .key
        ),
    }
    return groups


def plans(direct):
    plans = read("../active_parent/plans.csv")
    plans = plans[plans.kept][
        [
            "key",
            "name",
            "new_low",
            "new_high",
            "new_second_n",
            "new_warning",
            "comparisons",
        ]
    ]
    dz = direct[direct.kind.ne("IC50")].copy()
    q = plans.merge(dz, how="left", on="key", validate="1:m")
    q["reach_both"] = (q.new_low * 1000 >= q.max_nM).astype(int).where(q.kind.notna())
    q["below_both"] = (q.new_high * 1000 < q.min_nM).astype(int).where(q.kind.notna())
    q["several"] = (q.documents >= 2).astype(int).where(q.kind.notna())
    q["within10"] = (q.spread10 == 0).astype(int).where(q.kind.notna())
    q["strict"] = (
        (q.several.eq(1) & q.within10.eq(1) & q.reach_both.eq(1))
        .astype(int)
        .where(q.kind.notna())
    )
    return q


def run(path, check):
    db = open_db(path)
    raw = read("measures.csv.gz")
    docs = documents(db, raw.document)
    db.close()
    dump("documents.csv", docs, check)
    raw = raw.merge(docs[["document", "type"]], on="document", validate="m:1")
    b = read("potency.csv")
    pd.testing.assert_frame_equal(b, summarize(raw), check_dtype=False)
    links = read("mechanisms.csv")
    a = read("all_binding.csv")
    groups = sensitivity(a, b, links, raw)
    t = (
        identities()
        .query('panel!="other"')[["key", "name", "panel", "registered", "inchikey"]]
        .merge(peaks(), on="key", validate="1:1")
    )
    status = read("../parent_levels/current.csv", usecols=["key", "result", "gap"])
    t = t.merge(status, on="key", validate="1:1")
    for label, keys in groups.items():
        t[label] = t.key.isin(keys).astype(int)
    genes = compare(b, links)
    ids = selected(genes)
    name = ids.groupby("key").gene.agg(lambda z: "|".join(sorted(set(z))))
    t["links"] = t.key.map(name)
    if not t.links.notna().eq(t.directional_stable.eq(1)).all():
        raise ValueError("bad target list")
    t["incomplete"] = t.result.eq("Too little data").astype(int)
    dump("coverage.csv", t, check)
    q = plans(genes)
    dump("plan_check.csv", q, check)
    rows = []
    for tag, z in [
        ("all", t),
        ("incomplete", t[t.incomplete == 1]),
        ("previously checked", t[t.incomplete == 0]),
        ("additional", t[t.panel == "added"]),
    ]:
        c = {k: int(z[k].sum()) for k in groups}
        s = b[b.key.isin(z.key) & b.kind.ne("IC50") & b.documents.ge(2)]
        rows.append(
            dict(
                group=tag,
                drugs=len(z),
                limits=int(z.min_uM.notna().sum()),
                **c,
                series=len(s),
                wide=int(s.spread10.sum()),
            )
        )
    dump("reach.csv", pd.DataFrame(rows), check)
    print(
        STUDY,
        rows[1]["drugs"],
        rows[1]["all_checks"],
        rows[1]["directional_stable"],
        q.key.nunique(),
        q[q.strict.eq(1)].key.nunique(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("database", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    run(a.database, not a.write)
