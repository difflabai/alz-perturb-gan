"""Check how two ways of reading the same draws recover source event differences."""

import json

import numpy as np

from policy import choose, read_rows, write_rows
from train import FORMULATION, ROOT, probabilities


def main():
    design = json.loads((ROOT / "design.json").read_text())
    source = read_rows("development.csv")
    actions = design["actions"]
    threshold = design["primary_threshold"]
    orientation = design["orientation"]
    rows = []
    for variant in FORMULATION["variants"]:
        rates = []

        def observe(draws):
            # Labels are -1 and +1. Map to the probability scale and enforce its bounds.
            rates.append([np.clip((d + 1) / 2, 0, 1).mean() for d in draws])

        fractions = []
        for seed in FORMULATION["seeds"]:
            hard = probabilities(
                variant,
                seed,
                True,
                observe_replay_draws=observe,
            )
            fractions.append([hard[r["subgroup"], r["arm"]] for r in source])
        if len(rates) != len(fractions):
            raise ValueError("Missing draw record for a seed")
        source_keys = [(r["subgroup"], r["arm"]) for r in source]
        positive = dict(zip(source_keys, np.mean(fractions, axis=0), strict=True))
        bounded = dict(zip(source_keys, np.mean(rates, axis=0), strict=True))
        observed = {
            (r["subgroup"], r["arm"]): int(r["events"]) / int(r["total"])
            for r in source
        }
        for g in design["stratum_sizes"]:
            soft = {a["name"]: bounded[g, a["source_arm"]] for a in actions}
            usual = {a["name"]: positive[g, a["source_arm"]] for a in actions}
            for a in actions:
                k = g, a["source_arm"]
                rows.append(
                    dict(
                        variant=variant,
                        subgroup=g,
                        action=a["name"],
                        observed_source=observed[k],
                        positive_fraction=positive[k],
                        bounded_mean=bounded[k],
                        original_choice=choose(usual, actions, threshold, orientation),
                        exploratory_choice=choose(
                            soft, actions, threshold, orientation
                        ),
                    )
                )
    write_rows("readout.csv", rows)


if __name__ == "__main__":
    main()
