"""Mark prior assay exposure conservatively, retaining every original model rank."""

import sys
from collections import defaultdict
from functools import cache
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from structures import UNCHARGER

TAUTOMER = rdMolStandardize.TautomerEnumerator()
TAUTOMER.SetRemoveSp3Stereo(False)
TAUTOMER.SetRemoveBondStereo(False)


@cache
def keys(smiles):
    mol = UNCHARGER.uncharge(Chem.MolFromSmiles(smiles))
    std = Chem.MolToInchiKey(mol)
    taut = Chem.MolToSmiles(TAUTOMER.Canonicalize(mol))
    return (std, std.split("-")[0], taut)


def main():
    RDLogger.DisableLog("rdApp.warning")
    market = pd.read_csv(HERE / "marketed_predictions.csv")
    primary = pd.read_csv(HERE.parent / "amyloid/primary.csv")
    primary = primary[~primary.vehicle]
    alts = pd.read_csv(HERE / "alternative_identities.csv", keep_default_na=False)
    registry = pd.read_csv(HERE / "registry_matches.csv", keep_default_na=False)
    evidence = []
    for row in registry.itertuples(index=False):
        evidence.append(
            (
                int(row.rank),
                row.screen_name,
                row.comparison,
                row.source,
                str(row.record_id),
                row.match_detail,
            )
        )
    key_indexes = [defaultdict(set) for _ in range(3)]
    for row in market.itertuples(index=False):
        for i, k in enumerate(keys(row.parent)):
            key_indexes[i][k].add(int(row.rank))
    for row in alts[alts.status == "found"].itertuples(index=False):
        raw = Chem.MolFromSmiles(row.smiles)
        if raw is None:
            continue
        for frag in Chem.GetMolFrags(raw, asMols=True):
            if not any(a.GetAtomicNum() == 6 for a in frag.GetAtoms()):
                continue
            for i, (k, kind) in enumerate(
                zip(
                    keys(Chem.MolToSmiles(frag)),
                    [
                        "full InChIKey",
                        "stereo-unspecified connectivity",
                        "stereo-aware canonical tautomer",
                    ],
                )
            ):
                for rank in sorted(key_indexes[i].get(k, set())):
                    evidence.append(
                        (
                            rank,
                            row.screen_name,
                            "possible " + kind + " in alternate identity",
                            "PubChem alternate",
                            str(row.cid),
                            row.query,
                        )
                    )
    table = pd.DataFrame(
        evidence,
        columns=[
            "original_rank",
            "screen_name",
            "method",
            "source",
            "record",
            "detail",
        ],
    ).drop_duplicates()
    table = table.merge(
        primary[["screen_name", "source_row", "ab42", "ratio", "survival"]],
        on="screen_name",
        validate="many_to_many",
    )
    table.sort_values(
        ["original_rank", "source_row", "source", "method", "record"]
    ).to_csv(HERE / "prior_exposure_evidence.csv", index=False)
    audit = market.rename(columns={"rank": "original_rank"}).copy()
    audit["prior_screen_names"] = audit.original_rank.map(
        table.groupby("original_rank").screen_name.agg(
            lambda x: " | ".join(sorted(set(x)))
        )
    ).fillna("")
    audit["identity_decision"] = "no earlier match identified"
    # Curated review resolves evidence-only and catalog-specific ambiguities; every
    # exclusion has an assay-name link or a named market identity concern.
    decisions = pd.read_csv(
        HERE / "reviewed_identity_decisions.csv", keep_default_na=False
    ).set_index("original_rank", verify_integrity=True)
    for row in decisions.itertuples():
        if (
            audit.loc[audit.original_rank == row.Index, "ingredient"].item()
            != row.ingredient
        ):
            raise ValueError(f"Market rank/ingredient mismatch {row.Index}")
        audit.loc[audit.original_rank == row.Index, "identity_decision"] = row.decision
    unmatched = set(table.original_rank) - set(decisions.index)
    if unmatched:
        raise ValueError(f"Unreviewed alias evidence at ranks {sorted(unmatched)}")
    seen = {}
    for row in audit.itertuples():
        if row.identity_decision != "no earlier match identified":
            continue
        key = keys(row.parent)[1]
        if key in seen:
            audit.loc[audit.original_rank == row.original_rank, "identity_decision"] = (
                f"same market connectivity as original rank {seen[key]}"
            )
        else:
            seen[key] = row.original_rank
    audit["retained"] = audit.identity_decision == "no earlier match identified"
    audit.to_csv(HERE / "market_identity_audit.csv", index=False)
    fresh = audit[audit.retained].copy()
    fresh.insert(0, "reviewed_rank", range(1, len(fresh) + 1))
    fresh.to_csv(HERE / "identity_checked_market.csv", index=False)
    print(audit.identity_decision.value_counts().to_string())


if __name__ == "__main__":
    main()
