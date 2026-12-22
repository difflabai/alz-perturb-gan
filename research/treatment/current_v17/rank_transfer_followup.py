"""Post-ranking check of endpoints that the registry did not separate. No rescoring."""

import argparse
import math

from iteration_scope import local_imports, require_local

with local_imports():
    import completion_data
    import transfer_inputs as src
require_local(completion_data, src)

D = src.HELD
OUT = src.OUTPUT


def records():
    if D == "alz":
        source = "https://pmc.ncbi.nlm.nih.gov/articles/PMC7003728/"
        second = "https://pmc.ncbi.nlm.nih.gov/articles/PMC4664126/"
        return [
            (
                "NCT00071721",
                "valproic_acid",
                "discontinuation due to adverse events",
                25,
                153,
                12,
                160,
                "Study medication and study participation differ. Some people returned for assessments after stopping treatment.",
                "Adverse events and tolerability",
                source,
            ),
            (
                "NCT00071721",
                "valproic_acid",
                "death",
                9,
                153,
                12,
                160,
                "Safety paragraph. Registry flow has no separate exit reason.",
                "Adverse events and tolerability",
                source,
            ),
            (
                "NCT00368459",
                "raloxifene",
                "serious adverse event",
                2,
                21,
                1,
                21,
                "Three people. Do not sum their separate events.",
                "Safety and tolerability",
                second,
            ),
            (
                "NCT00368459",
                "raloxifene",
                "death",
                1,
                21,
                0,
                21,
                "One participant died. Counts alone cannot show cause.",
                "Safety and tolerability",
                second,
            ),
        ]
    if D == "copd":
        source = "https://pmc.ncbi.nlm.nih.gov/articles/PMC9053004/"
        return [
            (
                "NCT01862536",
                "tadalafil",
                "death in registry",
                5,
                23,
                1,
                13,
                "Registry event group sizes differ from the article. Keep the original warning.",
                "All-cause mortality",
                "https://clinicaltrials.gov/study/NCT01862536?tab=results",
            ),
            (
                "NCT01862536",
                "tadalafil",
                "death by assignment",
                5,
                28,
                1,
                14,
                "Article text says three of five deaths preceded any dose. Table 4 even describes one before randomization. No exposed risk calculation.",
                "Table 4 and accompanying text",
                source,
            ),
            (
                "NCT01862536",
                "tadalafil",
                "withdrawal for intolerance by assignment",
                3,
                28,
                0,
                14,
                "Use randomized totals as reported. The registry gives no separate count for adverse event exits.",
                "Safety and withdrawals",
                source,
            ),
        ]
    raise ValueError("Unexpected project")


def review(check):
    data = src.read(OUT / "trials.csv")
    table = {a["trial"]: a for a in data if a["sequence"] == "1"}
    out = []
    for n, name, what, a, na, b, nb, context, location, source in records():
        row = table[n]
        if (
            row["name"] != name
            or row["exit_alert"] != "unknown"
            or row["ae_active"]
            or row["ae_control"]
        ):
            raise ValueError("Check registry")
        registry = (int(row["started_active"]), int(row["started_control"]))
        if registry != ((23, 13) if D == "copd" else (na, nb)):
            raise ValueError("Check groups")
        delta, lo, hi = completion_data.interval(a, b, na, nb)
        if what in ("death in registry", "serious adverse event"):
            key = "deaths_per_100" if what == "death in registry" else "serious_per_100"
            if not math.isclose(float(row[key]), delta, abs_tol=1e-10):
                raise ValueError("Different result")
        out.append(
            {
                "trial": n,
                "drug": name,
                "what": what,
                "active": a,
                "n_active": na,
                "placebo": b,
                "n_placebo": nb,
                "extra_per_100": delta,
                "lower": lo,
                "upper": hi,
                "detail": context,
                "location": location,
                "source": source,
            }
        )
    src.save(OUT / "followup.csv", out, check)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    for r in review(cli.parse_args().check):
        print(r["what"], *(round(r[k], 2) for k in ("extra_per_100", "lower", "upper")))
