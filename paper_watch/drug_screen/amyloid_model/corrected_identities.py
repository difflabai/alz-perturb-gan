"""Repeat the frozen evaluation after reconciling salts, heterogeneous products and chemical identities."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import train_model as base
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize as std
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

# Only use a declared salt and the corresponding observed neutral fragment formula.
# These rules apply to previously rejected rows. Duplicate identical active ions collapse.
COUNTERION_FORMULAS = {
    "CITRATE": "C6H8O7",
    "OLAMINE": "C2H7NO",
    "SUCCINATE": "C4H6O4",
    "TRIETHYLAMINE": "C6H15N",
    "PAMOATE": "C23H16O6",
    "EDISYLATE": "C2H6O6S2",
    "SALICYLATE": "C7H6O3",
    "GLUCONATE": "C6H12O7",
    "ESTOLATE": "C12H26O4S",
    "TROMETHAMINE": "C4H11NO3",
    "BENZOATE": "C7H6O2",
    "ESTROPIPATE": "C4H10N2",
    "MALATE": "C4H6O5",
    "ERBUMINE": "C4H11N",
    "BESYLATE": "C6H6O3S",
    "MEGLUMINE": "C7H17NO5",
    "NAPHTHALENESULFONATE": "C10H8O6S2",
    "ISETHIONATE": "C2H6O4S",
    "STEARATE": "C18H36O2",
    "LACTATE": "C3H6O3",
    "SULFOSALICYLATE": "C7H6O6S",
}
METAL_EXCLUSIONS = {
    "LITHIUM CITRATE": "citrate alone omits lithium",
    "CALCIUM GLUCEPTATE": "glucoheptonate alone omits calcium",
    "BISMUTH SUBSALICYLATE": "salicylate alone omits bismuth",
    "PYRITHIONE ZINC": "pyrithione alone omits the complexed zinc",
}
UN = std.Uncharger()
TE = std.TautomerEnumerator()
TE.SetRemoveSp3Stereo(False)
TE.SetRemoveBondStereo(False)


def salt_parent(name, smiles):
    salt = COUNTERION_FORMULAS.get(name.split()[-1])
    if not smiles or not salt:
        return "", ""
    fragments = Chem.GetMolFrags(Chem.MolFromSmiles(smiles), asMols=True)
    actives = set()
    removed = set()
    for fragment in fragments:
        if not any(a.GetAtomicNum() == 6 for a in fragment.GetAtoms()):
            continue
        neutral = UN.uncharge(fragment)
        if CalcMolFormula(neutral) == salt:
            removed.add(Chem.MolToSmiles(neutral))
        else:
            actives.add(Chem.MolToSmiles(neutral))
    if len(actives) == 1 and len(removed) == 1:
        return actives.pop(), removed.pop()
    return "", ""


def make_panel(df, ids, extra, excluded_mixtures):
    rows = []
    for row in df.loc[~df.vehicle].itertuples():
        name = row.screen_name
        rec = ids.loc[name]
        parent = (
            base.parent_structure(rec.smiles)
            if rec.n_compounds == 1 and rec.smiles
            else ""
        )
        why = "original" if parent else "unresolved"
        dropped = ""
        if name in excluded_mixtures:
            why = "excluded: named multicomponent product without verified composition"
            parent = ""
        elif name in METAL_EXCLUSIONS:
            why = "excluded: " + METAL_EXCLUSIONS[name]
            parent = ""
        elif not parent and rec.n_compounds == 1:
            parent, dropped = salt_parent(name, rec.smiles)
            if parent:
                why = "named counterion"
        if (
            not parent
            and name in extra
            and name not in METAL_EXCLUSIONS
            and name not in excluded_mixtures
        ):
            parent = extra[name]
            why = "auxiliary verified identity"
        rows.append(
            [
                row.source_row,
                name,
                parent,
                why,
                dropped,
                row.ab42,
                row.ratio,
                row.survival,
            ]
        )
    evidence = pd.DataFrame(
        rows,
        columns=[
            "source_row",
            "screen_name",
            "parent",
            "decision",
            "removed_fragment",
            "ab42",
            "ratio",
            "survival",
        ],
    )
    usable = evidence[evidence.parent != ""].copy()
    # Standard InChI (all blocks) preserves enantiomers/protonation distinctions.
    by_key = defaultdict(set)
    for parent in usable.parent.unique():
        by_key[Chem.MolToInchiKey(Chem.MolFromSmiles(parent))].add(parent)
    synonyms = {s: min(vals) for vals in by_key.values() for s in vals}
    usable["parent"] = usable.parent.map(synonyms)
    panel = (
        usable.groupby("parent", sort=True)
        .agg(
            assay_names=("screen_name", lambda names: " | ".join(sorted(set(names)))),
            n_source_rows=("source_row", "size"),
            ab42=("ab42", "max"),
            ratio=("ratio", "max"),
            survival=("survival", "min"),
        )
        .reset_index()
    )
    panel["amyloid_only"] = (panel.ab42 <= 0.8) & (panel.ratio <= 1)
    panel["joint"] = panel.amyloid_only & (panel.survival >= 0.9)
    return panel, evidence


def augment_groups(parents, groups, broad):
    keys = defaultdict(list)
    for i, p in enumerate(parents):
        m = Chem.MolFromSmiles(p)
        keys[("frozen_family", groups[i])].append(i)
        keys[("inchi_block", Chem.MolToInchiKey(m).split("-")[0])].append(i)
        if broad:
            keys[
                (
                    "stereo_free_canonical_tautomer",
                    Chem.MolToSmiles(TE.Canonicalize(m), isomericSmiles=False),
                )
            ].append(i)
    a, b = [], []
    for ix in keys.values():
        a.extend([ix[0]] * len(ix))
        b.extend(ix)
    n = len(parents)
    _, group = connected_components(
        csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False
    )
    sizes = np.zeros(5, dtype=int)
    folds = np.zeros(n, dtype=int)
    members = [np.flatnonzero(group == g) for g in np.unique(group)]

    def sort_key(ix):
        return -len(ix), hashlib.sha256(
            "\n".join(sorted(parents[i] for i in ix)).encode()
        ).digest()

    for ix in sorted(members, key=sort_key):
        f = int(np.argmin(sizes))
        folds[ix] = f
        sizes[f] += len(ix)
    return group, folds


def score_split(panel, x, sim, groups, folds):
    y = panel[base.HEADS].to_numpy(dtype=float)
    scores = {}
    expected = float(sum(10 * panel.loc[folds == f, "joint"].mean() for f in range(5)))
    for model in base.MODELS:
        pred = np.empty_like(y)
        for f in range(5):
            te = folds == f
            pred[te] = base.fit_predict(
                model, x[~te], y[~te], x[te], sim[np.ix_(te, ~te)]
            )
        for i, s in enumerate(base.HEADS):
            panel[f"{model}_{s}"] = pred[:, i]
        res = base.assess(panel, folds, groups, model, expected)
        a = res["joint"]
        b = res["amyloid_only"]
        scores[model] = {
            "hits": a["joint_hits"],
            "families": a["distinct_hit_families"],
            "fold_hits": a["fold_joint_hits"],
            "p": a["random_tail_for_joint_hits"],
            "low_count": a["survival_failures"],
            "blind_hits": b["joint_hits"],
            "blind_low_count": b["survival_failures"],
            "pass_all": all(res["advance_checks"].values()),
        }
    return {
        "parents": len(panel),
        "joint": int(panel.joint.sum()),
        "families": len(np.unique(groups)),
        "n_fold": np.bincount(folds).tolist(),
        "expected_hits": expected,
        "scores": scores,
    }


def original_identity_pairs():
    original = pd.read_csv(base.HERE / "held_out.csv")
    groups = defaultdict(list)
    for i, parent in enumerate(original.parent):
        mol = UN.uncharge(Chem.MolFromSmiles(parent))
        key = Chem.MolToInchiKey(mol)
        tautomer = TE.Canonicalize(mol)
        for method, identity in (
            ("full InChIKey", key),
            ("connectivity", key.split("-")[0]),
            ("nonstereo SMILES", Chem.MolToSmiles(mol, isomericSmiles=False)),
            ("stereo-aware tautomer", Chem.MolToSmiles(tautomer)),
            ("nonstereo tautomer", Chem.MolToSmiles(tautomer, isomericSmiles=False)),
        ):
            groups[(method, identity)].append(i)
    matches = defaultdict(list)
    for (method, _), indexes in groups.items():
        for a, b in combinations(indexes, 2):
            matches[a, b].append(method)
    rows = []
    for (a, b), methods in sorted(matches.items()):
        first, second = original.iloc[a], original.iloc[b]
        rows.append(
            (
                first.assay_names,
                second.assay_names,
                first.fold,
                second.fold,
                first.joint,
                second.joint,
                " | ".join(sorted(methods)),
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "first_name",
            "second_name",
            "first_fold",
            "second_fold",
            "first_joint",
            "second_joint",
            "matched_by",
        ],
    )


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    RDLogger.DisableLog("rdApp.*")
    original_identity_pairs().to_csv(out / "original_identity_pairs.csv", index=False)
    source = pd.read_csv(base.DRUG_SCREEN / "amyloid/primary.csv")
    ids = pd.read_csv(
        base.DRUG_SCREEN / "amyloid/identities.csv", keep_default_na=False
    ).set_index("name", verify_integrity=True)
    market = pd.read_csv(base.HERE / "marketed_predictions.csv")
    reviewed = pd.read_csv(base.HERE / "reviewed_identity_evidence.csv")
    supported = pd.read_csv(base.HERE / "prior_exposure_evidence.csv")
    accepted = reviewed[reviewed.decision == "same_active"]
    pairs = set(zip(supported.original_rank, supported.screen_name))
    if not all((r.rank, r.screen_name) in pairs for r in accepted.itertuples()):
        raise ValueError("Missing evidence for a reviewed drug identity")
    verified = accepted.merge(
        market[["rank", "parent"]], on="rank", validate="many_to_one"
    ).set_index("screen_name", verify_integrity=True)
    extra = verified.parent.to_dict()
    registry = pd.read_csv(base.HERE / "registry_nonchemicals.csv")
    mixtures = set(registry.loc[registry.panel == "assay", "name"])
    summary = {}
    for key, excluded in [
        ("salts_and_aliases", set()),
        ("also_remove_benzalkonium", {"BENZALKONIUM CHLORIDE"}),
        ("also_remove_all_registry_mixtures_and_polymers", mixtures),
    ]:
        panel, rows = make_panel(source, ids, extra, excluded)
        x, similarity, original_groups, _ = base.structure_groups(
            panel.parent.to_list()
        )
        x = x.astype(float)
        summary[key] = {}
        for label, broad in [("conservative", False), ("broader_tautomer", True)]:
            groups, folds = augment_groups(
                panel.parent.to_list(), original_groups, broad
            )
            summary[key][label] = score_split(panel, x, similarity, groups, folds)
        if key == "also_remove_all_registry_mixtures_and_polymers":
            rows.loc[rows.decision != "original"].to_csv(
                out / "revised_assay_identities.csv", index=False
            )
    (out / "corrected_identity_results.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=base.HERE)
    main(parser.parse_args().output)
