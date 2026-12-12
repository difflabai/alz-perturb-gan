"""Check connectivity-specific forecasts against published human pharmacokinetics."""

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from transfer import CHEM, HERE, KEY, save

# https://doi.org/10.1111/bcp.13102 Table 1, Results (equilibrium dialysis)
# and abstract, respectively. The four pharmacokinetic profiles are a subset.
PEAKS = {100: [3650, 5700], 400: [9030, 13800]}
BINDING = 97.14
DDI = {100: (13, 1.4, 1.22, 1.50), 400: (11, 2.4, 2.11, 2.64)}
# https://doi.org/10.1111/bph.12053 Tables 1–3, Figure 3 and text.
OTHER_BOUND = 97.2
MEASUREMENTS = [
    ("human", "DP2_binding", 8.4),
    ("mouse", "DP2_binding", 8.1),
    ("rat", "DP2_binding", 8.5),
    ("rat", "aldose_reductase", 7.4),
    ("human", "aldose_reductase", 5.2),
    ("human", "aldehyde_reductase", 5.8),
    ("human", "eosinophil_migration", 7.6),
]


def potency():
    rows = []
    for species, assay, pic in MEASUREMENTS:
        n = 10 ** (9 - pic)
        ref = 1000 if species == "rat" else (10000 if species == "human" else np.nan)
        rows.append(
            {
                "species": species,
                "assay": assay,
                "pIC50": pic,
                "ic50_nm": n,
                "nominal_cell_over_ic50": ref / n,
            }
        )
    return pd.DataFrame(rows)


def load():
    a = pd.read_csv(HERE.parent / "registry.csv").set_index("code").loc[CHEM]
    m = Chem.MolFromSmiles(a.parent)
    if Chem.MolToInchiKey(m)[:14] != KEY or abs(Descriptors.MolWt(m) - 388.9) > 0.1:
        raise ValueError("Molecule mismatch")
    d = pd.read_csv(HERE / "models.csv")
    if not d.key.eq(KEY).all() or len(d) != 9:
        raise ValueError("Frozen forecasts")
    return d


def errors(data):
    z = data.loc[data.quantity.eq("unbound_plasma"), ["model", "estimate"]].copy()
    z["observed"] = 1 - BINDING / 100
    z["check"] = 1 - OTHER_BOUND / 100
    z["fold"] = np.maximum(z.observed / z.estimate, z.estimate / z.observed)
    z["log10_error"] = np.log10(z.fold)
    return z


def scenarios(data):
    b = data.loc[data.quantity.eq("brain_ratio")].set_index("model")
    q = errors(data).set_index("model")
    estimates = b.estimate.to_dict()
    factor = b.loc["ridge", "error_factor"]
    for suffix, fac in [("low", 1 / factor), ("high", factor)]:
        estimates["ridge_" + suffix] = estimates["ridge"] * fac
    binding = {
        "measurement": 1 - BINDING / 100,
        "sensitivity": 1 - OTHER_BOUND / 100,
        "ridge": q.loc["ridge", "estimate"],
    }
    rows = []
    for dose, values in PEAKS.items():
        for phase, total in zip(["lower", "higher"], values, strict=True):
            for label, u in binding.items():
                plasma = total * u
                for method, p in estimates.items():
                    brain = plasma * p
                    rows.append(
                        {
                            "mg_per_administration": dose,
                            "peak": phase,
                            "protein": label,
                            "ratio_model": method,
                            "unbound_fraction": u,
                            "total_peak_nm": total,
                            "free_plasma_nm": plasma,
                            "ratio": p,
                            "brain_scenario_nm": brain,
                            "relative_to_binding": brain / 10 ** (9 - 8.4),
                            "rat_over_scenario": 1000 / brain,
                            "human_over_scenario": 10000 / brain,
                            "needed_for_rat": 1000 / plasma,
                            "needed_for_human": 10000 / plasma,
                        }
                    )
    return pd.DataFrame(rows)


def published():
    return pd.DataFrame(
        [
            {
                "mg_per_administration": dose,
                "n": n,
                "s_warfarin_auc_ratio": x,
                "lower": lo,
                "upper": hi,
            }
            for dose, (n, x, lo, hi) in DDI.items()
        ]
    )


def main(write):
    d = load()
    cases = scenarios(d)
    for k, x in [
        ("binding", errors(d)),
        ("potency", potency()),
        ("exposure", cases),
        ("interaction", published()),
    ]:
        save(k, x, write)
    print(errors(d).round(4).to_string(index=False))
    print(
        cases.query("protein=='measurement' and ratio_model=='ridge'")
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    main(p.parse_args().write)
