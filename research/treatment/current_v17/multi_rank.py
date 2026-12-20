"""Freeze the v21 target and molecule lists. No clinical results are read."""

import argparse
import json

import numpy as np

import multi_first as forecast
import multi_inputs as g
from multi_inputs import HERE, OUT, publish, read, stamp

DIRECT = "direct"
MODEL = "generated"
REFERENCE = "reference"
BASE = {
    MODEL: "ParticleGAN v21",
    DIRECT: "Measured change",
    "projected": "Compressed change",
    "abundance": "Reference abundance",
    "separate": "Separate v17",
    "conditional": "Joint v17",
    "popularity": "Number of drugs",
    "other": "Other indications",
    "enrolled": "Enrollment",
}
SCORES = {
    f"{prefix}_{k}": f"CellGemma {n} with {BASE[k]}"
    for prefix, n in [("gene", "reversal"), ("delta", "change")]
    for k in (MODEL, DIRECT, "projected")
}
D = g.cf.D
BUDGET = 2 if D == "osteo" else 5
NAMES = ["target", "molecule"]
ROUNDS = [HERE.parents[1] / "rounds" / ("2026-12-20-more-" + k) for k in NAMES]


def cosine(response, direction):
    n = np.linalg.norm(response, axis=1) * np.linalg.norm(direction)
    prod = response @ direction
    if not np.isfinite(n).all() or not np.isfinite(prod).all():
        raise ValueError("Invalid vector")
    return np.divide(prod, n, where=n > 0, out=np.zeros_like(n))


def molecule(full, values, profiles, vocab):
    keys = [a["key"] for a in json.loads((OUT / "panel.json").read_text())]
    d = full.set_index("parent", verify_integrity=True).loc[keys].reset_index()
    changes = {}
    for name in g.STATES:
        blocks = profiles[profiles.state.eq(name)]
        z = values[name].astype(float)
        if blocks.key.tolist() != ["blank", *keys] or z.shape != (
            len(blocks),
            len(vocab),
        ):
            raise ValueError("Input alignment")
        changes[name] = z[1:] - z[0]
    for k in (MODEL, DIRECT, "projected"):
        direction = -vocab[k].to_numpy()
        d["gene_" + k] = cosine(changes[k], direction)
        d["delta_" + k] = cosine(changes[k] - changes[REFERENCE], direction)
    return d


def sets():
    g.verify()
    full = read(OUT / "targets.csv")
    small = molecule(
        full, forecast.frozen(), read(OUT / "prompts.csv"), read(OUT / "tokens.csv.gz")
    )
    return [(full, BASE, BUDGET), (small, BASE | SCORES, min(4, len(small) // 2))]


def rank(t, key, n):
    if (
        n < 1
        or len(t) < n
        or not t.parent.is_unique
        or not np.isfinite(t[key].to_numpy()).all()
    ):
        raise ValueError("Invalid list")
    return (
        t.sort_values([key, "parent"], ascending=[False, True]).head(n).parent.to_list()
    )


def receipt():
    items = [
        OUT / "inputs.json",
        OUT / "prompts.json",
        OUT / "first/run.json",
        OUT / "molecules.csv",
        OUT / "context_hashes.csv",
        HERE / "multi_rank.py",
        HERE / "multi_first.py",
        HERE / "multi_inputs.py",
        HERE / "MULTI_PLAN.md",
    ]
    return {
        str(p.relative_to(HERE.parents[1])): stamp(p)
        for p in items + [r / k for r in ROUNDS for k in ("picks.json", "round.json")]
    }


def run(check):
    for i, (t, rule, n) in enumerate(sets()):
        if i:
            publish(OUT / "molecules.csv", t, check)
        description = {
            "title": "Additional placebo comparisons · "
            + ("CellGemma and molecule" if i else "mapped targets"),
            "endpoint": "Favorable estimate on one specified primary measure with a two-sided P below 0.05 or a 95% interval excluding no effect.",
            "design": "Historical trial lookup. First matching dose, largest additional trial per parent. Distinct clinical outcomes. This does not establish safety or benefit for an individual.",
            "source": "research/treatment/current_v17/MULTI_PLAN.md",
        }
        publish(
            ROUNDS[i] / "picks.json", {v: rank(t, k, n) for k, v in rule.items()}, check
        )
        publish(ROUNDS[i] / "round.json", description, check)
        print(D, len(t), next(iter(rule)), n, len(rule), flush=True)
    publish(OUT / "lock.json", receipt(), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
