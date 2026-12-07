"""Compute illustrative local cost headroom from the published randomized service comparison."""

import argparse
import sys
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import read, table


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    scenario = read(HERE / "service_inputs.csv")[0]
    cost, qaly = (Decimal(scenario[k]) for k in ("cost_difference", "qaly_difference"))
    rows = []
    for value in scenario["values_per_qaly"].split():
        price = Decimal(value)
        rows.append(
            [
                scenario["currency"],
                value,
                f"{price * qaly:.2f}",
                f"{price * qaly - cost:.2f}",
            ]
        )
    table(
        HERE / "service_budget.csv",
        [
            "currency",
            "value_per_qaly",
            "maximum_total_incremental_cost",
            "extra_cost_headroom_after_observed_cost",
        ],
        rows,
        args.write,
    )
    if scenario["index_cost_difference"]:
        index = Decimal(scenario["index_cost_difference"])
        later_saving = index - cost
        table(
            HERE / "downstream_costs.csv",
            [
                "added_index_cost",
                "implied_later_saving",
                "fraction_of_later_saving_for_budget_neutrality",
            ],
            [[index, later_saving, f"{index / later_saving:.6f}"]],
            args.write,
        )


if __name__ == "__main__":
    main()
