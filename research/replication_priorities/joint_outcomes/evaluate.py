"""Bound a joint clinical outcome and check a forecast using an observed efficacy margin."""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import (
    ARMS,
    arms,
    brier,
    read,
    simultaneous_arm_interval,
    table,
)


@dataclass(frozen=True)
class Arm:
    n: int
    favorable: int
    efficacy_n: int
    harm: int
    harm_n: int
    either: int | None

    @classmethod
    def parse(cls, row, direction):
        n, e, ne, h, nh = (
            int(row[k])
            for k in (
                "assigned_n",
                "efficacy_events",
                "efficacy_n",
                "harm_events",
                "harm_n",
            )
        )
        if direction not in ("favorable", "unfavorable") or not (
            0 <= e <= ne <= n and 0 <= h <= nh and ne > 0
        ):
            raise ValueError("Invalid endpoint margins")
        either = int(row["either_unfavorable"]) if row["either_unfavorable"] else None
        return cls(n, e if direction == "favorable" else ne - e, ne, h, nh, either)

    def bounds(self, harm_events, harm_n):
        if not 0 <= harm_events <= harm_n <= self.n:
            raise ValueError(
                "Safety counts do not reconcile after reassigning crossovers"
            )
        max_harm = harm_events + self.n - harm_n
        return max(0, self.favorable - max_harm), min(
            self.favorable + self.n - self.efficacy_n, self.n - harm_events
        )


def configurations(pair, moved):
    active, control = pair
    if not 0 <= moved <= active.harm_n:
        raise ValueError("Invalid crossover count")
    # Some comparator-assigned patients entered the active safety group. The same
    # event count leaves the active group and enters the comparator group.
    for x in range(
        max(0, active.harm - (active.harm_n - moved)), min(moved, active.harm) + 1
    ):
        yield (
            active.bounds(active.harm - x, active.harm_n - moved),
            control.bounds(control.harm + x, control.harm_n + moved),
        )


def contrast(pair, bounds, uncertainty=False):
    (a_lo, a_hi), (c_lo, c_hi) = bounds
    a, c = pair
    if uncertainty:
        return (
            simultaneous_arm_interval(a_lo, a.n)[0]
            - simultaneous_arm_interval(c_hi, c.n)[1],
            simultaneous_arm_interval(a_hi, a.n)[1]
            - simultaneous_arm_interval(c_lo, c.n)[0],
        )
    return a_lo / a.n - c_hi / c.n, a_hi / a.n - c_lo / c.n


def envelope(values):
    return min(lo for lo, _ in values), max(hi for _, hi in values)


def checked(study, pair):
    config = list(configurations(pair, int(study["comparator_in_active_safety"])))
    measured = all(a.either is not None for a in pair)
    if measured:
        if len(config) != 1 or any(
            a.n != a.efficacy_n or a.n != a.harm_n for a in pair
        ):
            raise ValueError("Reported unions require aligned full denominators")
        point = [a.n - a.either for a in pair]
        if not all(lo <= v <= hi for (lo, hi), v in zip(config[0], point, strict=True)):
            raise ValueError("Reported union conflicts with margins")
        joint = [tuple((v, v) for v in point)]
    else:
        if any(a.either is not None for a in pair):
            raise ValueError("Need both joint counts to evaluate the measured contrast")
        joint = config
    return config, joint, measured


def output_numbers(values):
    return ["" if v is None else f"{v:.10f}" for v in values]


def source_models(folder):
    raw = [int(r["events"]) / int(r["total"]) for r in arms(folder / "development.csv")]
    seeds = [
        [
            float(r["positive_risk"])
            for r in arms(folder / f"enriched_primary_{seed}.csv")
        ]
        for seed in (22, 251)
    ]
    return {
        "earlier trial frequencies": raw,
        "ParticleGAN": [mean(v) for v in zip(*seeds, strict=True)],
    }


def projected(study, pair, measured, observed_range, models):
    reports = []
    predictions = {}
    for name, risks in models.items():
        q = [
            a.favorable / a.efficacy_n * (1 - h)
            for a, h in zip(pair, risks, strict=True)
        ]
        p = q[0] - q[1]
        lo, hi = observed_range
        minerr = max(0, lo - p, p - hi)
        maxerr = max(abs(p - lo), abs(p - hi))
        scores = brier(q, [(a.n - a.either) / a.n for a in pair]) if measured else None
        reports.append(
            [
                study,
                name,
                *output_numbers([*q, 100 * p, 100 * minerr, 100 * maxerr, scores]),
            ]
        )
        predictions[name] = p
    a = predictions["earlier trial frequencies"]
    b = predictions["ParticleGAN"]
    wins = [abs(a - y) - abs(b - y) for y in observed_range]
    winner = (
        "ParticleGAN"
        if min(wins) > 0
        else "earlier trial frequencies"
        if max(wins) < 0
        else "unresolved"
    )
    return reports, winner


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    cli.add_argument(
        "--fit-dir",
        type=Path,
        required=True,
        help="Historical harm counts and the two enriched primary seed forecasts",
    )
    args = cli.parse_args()
    models = source_models(args.fit_dir)
    source = read(HERE / "counts.csv")
    arm_rows = []
    comparisons = []
    prediction_rows = []
    for study in read(HERE / "studies.csv"):
        name = study["study"]
        raw = [r for r in source if r["study"] == name]
        by_arm = {r["arm"]: r for r in raw}
        if set(by_arm) != set(ARMS) or len(raw) != 2:
            raise ValueError(f"Expected one row per arm in {name}")
        pair = [Arm.parse(by_arm[a], study["efficacy_direction"]) for a in ARMS]
        config, joint, measured = checked(study, pair)
        marg = envelope([contrast(pair, q) for q in config])
        obs = envelope([contrast(pair, q) for q in joint])
        unc = envelope([contrast(pair, q, True) for q in joint])
        for i, (label, a) in enumerate(zip(ARMS, pair, strict=True)):
            lo, hi = envelope([q[i] for q in config])
            observed = a.n - a.either if measured else None
            both = a.n - a.favorable + a.harm - a.either if measured else None
            arm_rows.append(
                [
                    name,
                    label,
                    a.n,
                    lo,
                    hi,
                    "" if observed is None else observed,
                    "" if both is None else both,
                ]
            )
        winner = ""
        if study["role"] == "evaluation":
            all_models = dict(models)
            if measured:
                all_models["observed margins assuming independence"] = [
                    a.harm / a.n for a in pair
                ]
            rows, winner = projected(name, pair, measured, obs, all_models)
            prediction_rows.extend(rows)
        comparisons.append(
            [
                name,
                study["role"],
                int(measured),
                *output_numbers([100 * v for v in (*marg, *obs, *unc)]),
                winner,
            ]
        )
    for filename, columns, rows in [
        (
            "arm_bounds.csv",
            "study,arm,assigned_n,marginal_lower_count,marginal_upper_count,observed_joint_favorable,both_unfavorable_observed",
            arm_rows,
        ),
        (
            "contrasts.csv",
            "study,role,measured_joint,marginal_lower_pp,marginal_upper_pp,joint_lower_pp,joint_upper_pp,sampling_lower_pp,sampling_upper_pp,closer_contrast_forecast",
            comparisons,
        ),
        (
            "forecasts.csv",
            "study,method,predicted_active_risk,predicted_control_risk,predicted_difference_pp,min_possible_error_pp,max_possible_error_pp,brier_on_observed_joint",
            prediction_rows,
        ),
    ]:
        table(HERE / filename, columns.split(","), rows, args.write)


if __name__ == "__main__":
    main()
