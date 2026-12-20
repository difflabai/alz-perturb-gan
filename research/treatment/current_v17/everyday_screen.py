"""Screen protocol fields and rankable parent structures without opening clinical results."""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

import context_data as cd
from context_data import HERE, D, read, stamp
from v17 import VERSION, configuration

COMMON = Path(os.environ["LUNG"]).resolve() / "research/treatment"
SHARED = [
    "trial_effects/trial_rank.py",
    "trial_effects/registry.py",
    "human_targets/rank_targets.py",
    "human_targets/resources.py",
]


PLAN = {
    "copd": "9039d93cfb8a1f03909826b0004fd607bda30f3b",
    "osteo": "f61c40118abbd354d9ba76d60be982b12d24bda4",
    "alz": "5771653ab8c0a7f37c19b12c402b434d634b6b78",
}
VERSION_CT = {"apiVersion": "2.0.5", "dataTimestamp": "2026-12-15T10:00:05"}
N_PROTOCOLS = {"copd": 493, "osteo": 202, "alz": 469}
N_KEEP = {"copd": 81, "osteo": 13, "alz": 78}
PATTERN = {
    "copd": "(st[ .\\-]*|saint )george|\\bSGRQ",
    "alz": "\\bADCS..?ADL|\\biADL\\b|\\biADCS..ADL|\\bADL\\b|activities of daily living|disability assessment for dementia|dementia assessment of disability|\\bDAD\\b|daily (activities|functioning)|\\bADCS.?.(i|m)?ADL|functional activities questionnaire|\\bFAQ\\b|disability assessment in dementia|activities daily living",
    "osteo": "fracture|vertebral deform|morphometric",
}
OUT = HERE / "everyday"
PRIOR = HERE.parent / "direct_trials"
INPUTS = [
    "EVERYDAY_PLAN.md",
    "everyday_review.csv",
    "everyday_screen.py",
    "../direct_trials/search.csv",
    "multi/combined.csv",
    "../direct_trials/records.csv",
    "context/differences.csv.gz",
    "context/profiles.csv.gz",
    "blood/profiles.csv.gz",
    "blood/axes.csv.gz",
    "multi/tokens.csv.gz",
    "../formulation.json",
]
DATA = ["screen.csv", "protocols.csv", "targets.csv", "links.csv", "panel.csv"]


def save(p, value, check):
    cd.publish(OUT / p, value, check)


def hashes():
    z = {p: stamp(HERE / p) for p in INPUTS}
    z.update({"common/" + p: stamp(COMMON / p) for p in SHARED})
    z.update({"everyday/" + p: stamp(OUT / p) for p in DATA})
    return {
        "plan": PLAN[D],
        "files": z,
        "release": VERSION,
        "recipe": "unified_v21",
        "snapshot": VERSION_CT,
    }


def frozen():
    cd.frozen()
    ref = json.loads((OUT / "source.json").read_text())
    if ref != hashes():
        raise ValueError("Study records changed")


def select(root):
    if json.loads((root / "version.json").read_text()) != VERSION_CT:
        raise ValueError("Use a matching protocol snapshot")
    matches = read(HERE / "everyday_review.csv").set_index(
        "trial", verify_integrity=True
    )
    db = read(PRIOR / "search.csv")
    db = db[db.condition_search == 1]
    if len(db) != N_PROTOCOLS[D] or db.trial.nunique() != len(db):
        raise ValueError("Snapshot incomplete")
    earlier = set(read(HERE / "multi" / "combined.csv").trial)
    other = set(read(PRIOR / "records.csv").trial)
    records = []
    contrasts = []
    seen = set()
    for item in db.sort_values("trial").itertuples():
        path = root / D / (item.trial + ".json")
        if stamp(path) != item.protocol_sha256:
            raise ValueError(item.trial)
        doc = json.loads(path.read_bytes())
        if "resultsSection" in doc or not doc.get("hasResults"):
            raise ValueError("Not a protocol-only record with posted results")
        s = doc["protocolSection"]
        design = s["designModule"]
        plan = design["designInfo"]
        if (
            plan["allocation"] != "RANDOMIZED"
            or plan["interventionModel"] != "PARALLEL"
        ):
            raise ValueError("Different design")
        mask = plan.get("maskingInfo", {}).get("masking", "")
        n = design.get("enrollmentInfo", {}).get("count", 0)
        mod = s.get("armsInterventionsModule", {})
        g = mod.get("armGroups", [])
        iv = mod.get("interventions", [])
        names = [
            l["name"]
            for l in iv
            if l.get("type") in ("DRUG", "DIETARY_SUPPLEMENT", "BIOLOGICAL")
            and "placebo" not in l["name"].casefold()
        ]
        pl = [
            i + 1
            for i, r in enumerate(g)
            if r.get("type") == "PLACEBO_COMPARATOR"
            or "placebo" in r.get("label", "").casefold()
        ]
        outcomes = {}
        for k in ["primary", "secondary"]:
            data = s.get("outcomesModule", {}).get(k + "Outcomes", [])
            for ix, t in enumerate(data, 1):
                if re.search(PATTERN[D], t["measure"], re.IGNORECASE):
                    outcomes[k[0] + str(ix)] = t
        info = {
            "trial": item.trial,
            "enrolled": n,
            "arms": len(g),
            "mask": mask,
            "placebos": len(pl),
            "matches": "|".join(outcomes),
            "previous": item.trial in earlier,
            "other_review": item.trial in other,
        }
        reason = next(
            (
                r
                for r, test in [
                    ("size", n < 40),
                    ("mask", mask not in ("DOUBLE", "TRIPLE", "QUADRUPLE")),
                    ("intervention", not names),
                    ("placebo", len(pl) != 1),
                    ("endpoint", not outcomes),
                ]
                if test
            ),
            None,
        )
        if reason is None:
            hit = matches.loc[item.trial]
            seen.add(item.trial)
            if int(hit.control) != pl[0]:
                raise ValueError("Mismatched placebo")
            reason = hit.reason
            if reason == "include":
                i = int(hit.active)
                if i in pl or i < 1 or i > len(g):
                    raise ValueError("Wrong active arm")
                t = outcomes[hit.which]
                contrasts.append(
                    dict(
                        **info,
                        drug=hit.drug,
                        parent=hit.parent,
                        active=i,
                        control=pl[0],
                        which=hit.which,
                        active_label=g[i - 1]["label"],
                        control_label=g[pl[0] - 1]["label"],
                        names="|".join(names),
                        measure=t["measure"],
                        scheduled=t.get("timeFrame", ""),
                        title=s["identificationModule"]["briefTitle"],
                        condition="|".join(s["conditionsModule"]["conditions"]),
                        updated=s["statusModule"]["lastUpdatePostDateStruct"]["date"],
                        protocol_sha256=item.protocol_sha256,
                    )
                )
        records.append(dict(**info, reason=reason))
    if seen != set(matches.index) or len(contrasts) != N_KEEP[D]:
        raise ValueError("Unexpected adjudications")
    t = pd.DataFrame(contrasts).sort_values(
        ["enrolled", "trial"], ascending=[False, True], ignore_index=True
    )
    if (
        t.groupby("drug").parent.nunique().max() != 1
        or t[t.parent != "unresolved"].groupby("parent").drug.nunique().max() != 1
    ):
        raise ValueError("Aliases or ambiguous mapping")
    t["selected"] = ~t.drug.duplicated()
    return pd.DataFrame(records), t


def eligible_structures(d, inventory):
    rows = []
    for r in d.itertuples():
        tag = r.parent
        if tag not in inventory.index:
            continue
        s = inventory.loc[tag]
        if s.parent != tag:
            raise ValueError(tag)
        if s.drugType != "Small molecule" and r.drug not in (
            "theophylline",
            "troriluzole",
        ):
            continue
        if not s.canonicalSmiles or "." in s.canonicalSmiles:
            continue
        mol = Chem.MolFromSmiles(s.canonicalSmiles)
        if mol is None or Chem.MolToInchiKey(mol) != s.inchiKey:
            raise ValueError("Unverified structure " + tag)
        mass = Descriptors.MolWt(mol)
        if mass > 1000:
            continue
        rows.append(
            {
                "key": tag,
                "name": s["name"].lower(),
                "smiles": s.canonicalSmiles,
                "um": 1,
                "inchikey": s.inchiKey,
                "weight": mass,
                "kind": s.drugType,
            }
        )
    df = pd.DataFrame(rows)
    if not df.inchikey.is_unique or not df.key.is_unique or len(df) < 2:
        raise ValueError("Panel problem")
    return df.sort_values("key", ignore_index=True)


def sources(t):
    sys.path.insert(0, str(COMMON / "trial_effects"))
    import trial_rank as tr

    inventory, hist, popular = tr.inventory()
    d = t[t.selected][
        ["trial", "drug", "parent", "enrolled", "previous", "other_review"]
    ].copy()
    panel = eligible_structures(d, inventory)
    gen = tr.symbols().set_index("target", verify_integrity=True)
    m = tr.mechanisms()
    m["parent"] = m.drug.map(inventory.parent)
    m = (
        m[m.parent.isin(d.parent)]
        .sort_values(["parent", "target", "drug", "mechanismOfAction", "actionType"])
        .reset_index(drop=True)
    )
    m["gene"] = m.target.map(gen.gene)
    genes = m.gene
    diff = read(cd.OUT / "differences.csv.gz").set_index("gene", verify_integrity=True)
    profiles = read(cd.OUT / "profiles.csv.gz").set_index("gene", verify_integrity=True)
    for k in cd.PAIRS:
        m[k] = genes.map(diff[k].abs()).fillna(0)
    m["covered"] = genes.isin(diff.index)
    m["abundance"] = genes.map(profiles.reference).fillna(0)
    m["other"] = m.target.map(hist).fillna(0).astype(int)
    m["popularity"] = m.target.map(popular).fillna(0).astype(int)
    m["gene"] = genes.fillna("")
    group = m.groupby("parent")
    d["mapped"] = d.parent.isin(m.parent)
    d["molecule"] = d.parent.isin(panel.key)
    for col in ["target", "gene"]:
        d[col] = d.parent.map(
            group[col].agg(lambda u: "|".join(sorted(set(u) - {""})))
        ).fillna("")
    cols = [*cd.PAIRS, "abundance", "other", "popularity"]
    for col in cols:
        d[col] = d.parent.map(group[col].max()).fillna(0)
    d["covered"] = d.parent.map(group.covered.max()).fillna(False).astype(bool)
    d["alphabetical"] = -d.drug.str.casefold().rank()
    if (
        not np.isfinite(d[cols].to_numpy()).all()
        or not d.loc[d.mapped | d.molecule, "parent"].is_unique
    ):
        raise ValueError("Ineligible ranking")
    return d, m, panel


def run(root, check):
    configuration()
    cd.frozen()
    screen, t = select(root)
    d, m, panel = sources(t)
    for k, v in zip(DATA, (screen, t, d, m, panel), strict=True):
        save(k, v, check)
    save("source.json", hashes(), check)
    frozen()
    print(
        D,
        len(screen),
        "screened",
        len(t),
        "contrasts",
        len(d),
        "parents",
        sum(d.mapped),
        "targets",
        sum(d.covered),
        "covered",
        len(panel),
        "structures",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.folder, a.check)
