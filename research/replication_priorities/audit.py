"""Score frozen drug-program shortlists against outcomes from separate trials."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = {"same drug": "anchor", "zero": "no_effect", "Gaussian": "gaussian",
           "empirical": "empirical", "primary": "primary", "challenger": "challenger"}
MULTIPLIERS = (0.5, 1.0, 2.0)


def read_csv(filename):
    with (ROOT / "inputs" / filename).open(newline="") as source:
        return list(csv.DictReader(source))


def index(rows, fields):
    table = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in table:
            raise ValueError(f"duplicate {fields}: {key}")
        table[key] = row
    return table


def ordering(scores):
    """All equally likely orders within ties to ten decimal places."""
    if any(not math.isfinite(value) for value in scores.values()):
        raise ValueError("nonfinite forecast")
    scores = {drug: round(value, 10) for drug, value in scores.items()}
    target = sorted(scores.values(), reverse=True)
    return [order for order in itertools.permutations(scores)
            if [scores[drug] for drug in order] == target]


def coverage(orders, positives, budget):
    counts = [len(positives.intersection(order[:budget])) for order in orders]
    mean = sum(counts) / len(counts)
    return dict(positive_programs=len(positives), min_found=min(counts),
                max_found=max(counts), mean_found=mean, mean_missed=len(positives)-mean,
                probability_find_all=counts.count(len(positives))/len(counts))


def audit():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for filename, spec in manifest["inputs"].items():
        data = (ROOT / "inputs" / filename).read_bytes()
        if hashlib.sha256(data).hexdigest() != spec["sha256"]:
            raise ValueError(f"source hash mismatch for {filename}")
    forecasts = index(read_csv("forecasts.csv"), ["drug"])
    drugs = sorted(drug for drug, in forecasts)
    if len(drugs) != 4:
        raise ValueError("this audit is designed for four programs")
    design = json.loads((ROOT / "inputs/design.json").read_text())
    margins = design["margins"]
    evidence = read_csv("evidence.csv")
    # Panel labels describe a split of distinct trials, never new observations.
    index(evidence, ["drug", "trial", "margin"])
    if {r["drug"] for r in evidence} != set(drugs):
        raise ValueError("evidence and forecast programs disagree")
    if {r["panel"] for r in evidence} - {"original", "additional", "anchor"}:
        raise ValueError("unknown trial panel")
    for row in evidence:
        margin = float(row["margin"])
        threshold = margin if design["margin_units"] == "points" else -math.log1p(-margin)
        if (float(row["lower_benefit_limit"]) > threshold) != (row["lower_limit_success"] == "True"):
            raise ValueError(f"confidence limit disagrees with success flag: {row}")
    pools = {"original": {"original"}}
    if any(row["panel"] == "additional" for row in evidence):
        pools["extended"] = {"original", "additional"}
    strict = index(read_csv("replication.csv"), ["pool", "drug", "margin"])
    curves = index(read_csv("planning_curves.csv"), ["drug", "method", "margin", "se_multiplier"])
    programs, rankings, results = [], [], []
    for pool, panels in pools.items():
        for margin in margins:
            positives = set()
            for drug in drugs:
                rows = [r for r in evidence if r["drug"] == drug and r["panel"] in panels
                        and float(r["margin"]) == margin]
                if not rows:
                    raise ValueError(f"missing comparison: {pool}, {margin}, {drug}")
                passed = [r["trial"] for r in rows if r["lower_limit_success"] == "True"]
                if passed:
                    positives.add(drug)
                programs.append(dict(pool=pool, margin=margin, drug=drug,
                                     heldout_trials=" | ".join(r["trial"] for r in rows),
                                     trials_clearing=" | ".join(passed), n_clearing=len(passed),
                                     n_trials=len(rows), all_clear=len(passed) == len(rows),
                                     strict_including_anchor=strict[pool, drug, str(margin)]["replicated"]))
            for method, column in METHODS.items():
                # Effects have no planned precision. Probability forecasts do.
                for multiplier in (None, *MULTIPLIERS):
                    if multiplier is None:
                        scores = {d: float(forecasts[d,][column]) for d in drugs}
                        target = "effect"
                    else:
                        scores = {d: float(curves[d, method, str(margin), f"{multiplier:g}"]["probability"])
                                  for d in drugs}
                        target = "confirmation probability"
                        if any(not 0 <= v <= 1 for v in scores.values()):
                            raise ValueError("invalid probability")
                    orders = ordering(scores)
                    context = dict(margin=margin, target=target, method=method,
                                   se_multiplier=multiplier)
                    if pool == "original":
                        for drug in drugs:
                            ranks = [order.index(drug)+1 for order in orders]
                            rankings.append(dict(**context, drug=drug, score=scores[drug],
                                                 best_rank=min(ranks), worst_rank=max(ranks)))
                    budgets = range(1, len(drugs)+1) if pool == "original" and margin == 0 else (2,)
                    for budget in budgets:
                        results.append(dict(pool=pool, **context, budget=budget,
                                            **coverage(orders, positives, budget)))
    return {"programs.csv": programs, "rankings.csv": rankings, "coverage.csv": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare committed results without writing")
    args = parser.parse_args()
    for filename, rows in audit().items():
        out = io.StringIO(newline="")
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        path = ROOT / filename
        if args.check:
            if path.read_bytes() != out.getvalue().encode():
                raise SystemExit(f"output differs: {filename}")
        else:
            path.write_bytes(out.getvalue().encode())
    print("Verified inputs and three shortlist tables.")


if __name__ == "__main__":
    main()
