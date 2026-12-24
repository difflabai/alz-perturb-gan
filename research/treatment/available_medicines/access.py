"""Render the price table from public aggregate records offline."""

import argparse
import csv
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(key):
    with (HERE / key).open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    by = {r["id"]: r for r in rows}
    if len(by) != len(rows):
        raise ValueError("Duplicate product")
    return by


def price(x, places):
    return str(Decimal(x).quantize(Decimal(places), rounding=ROUND_HALF_UP))


def price_rows(forms, us, uk, labs):
    if set(us) != set(labs) or set(forms) != (set(us) | set(uk)):
        raise ValueError("Incomplete market data")
    rows = []
    for k, f in forms.items():
        a, b, c = "—", "—", "—"
        name = f["ingredient"]
        if k in us:
            r = us[k]
            name = f"[{name}]({labs[k]['link']})"
            unit = {"ML": "mL", "GM": "g", "EA": "each"}[r["unit"]]
            a = "$" + price(r["usd"], "0.00001") + " / " + unit
        if k in uk:
            r = uk[k]
            b = "£" + price(r["gbp_per_unit"], "0.0001") + " / " + r["unit"]
            c = f"{int(r['items']):,}"
        rows.append(f"| {name} | {f['form']} | {a} | {b} | {c} |")
    return rows


def render():
    forms = read("forms.csv")
    us, uk, labs = [read(f"tables/{name}.csv") for name in ("us", "england", "labels")]
    rows = price_rows(forms, us, uk, labs)
    us_count = sum(int(r["priced_ndcs"]) for r in us.values())
    linked = sum(int(r["linked_ndcs"]) for r in us.values())

    def dollars(key, m):
        return "USD " + price(m * Decimal(us[key]["usd"]), "0.01")

    def delta(data, field):
        return 28 * (
            Decimal(data["roflumilast_250"][field])
            - Decimal(data["roflumilast"][field])
        )

    us_change = delta(us, "usd")
    gb_change = delta(uk, "gbp_per_unit")
    if not gb_change < 0 < us_change:
        raise ValueError("Review direction of strength comparisons")
    return (
        f"""# Where are these medicines available?

We found **{len(forms)} formulations** in US pharmacy data or English community dispensing, including **{len(us.keys() & uk.keys())} in both**. The table matches drug, form and strength. A listing cannot guarantee local stock, insurance coverage or an approved indication. A low unit price says nothing about the size of the benefit or the cost of monitoring.

* The US column gives [national average pharmacy acquisition cost](https://www.medicaid.gov/medicaid/prescription-drugs/pharmacy-pricing) as of 23 December 2026. Linked ingredient names open the US label for one matching package. Inhalation capsules require the correct device. The US price basis “each” is the agency's billing unit. No kit or course price has been inferred from it.
* For England the price is the [net ingredient cost](https://www.nhsbsa.nhs.uk/sites/default/files/2021-03/PCA_Background_Information_and_Methodology_v002.pdf) divided by quantity dispensed in October 2026. Items count entries on prescriptions for that formulation, including branded equivalents, regardless of indication. They do not count people or individual tablets. Community dispensing can understate hospital use.
* Neither column represents a bill to a patient. They measure different things in different currencies. A dash means we did not match a form in that particular extract. The trial product may differ by formulation, manufacturer, route or dose.

| Ingredient | Example presentation | US acquisition | England ingredient cost | England items |
|---|---|---:|---:|---:|
"""
        + "\n".join(rows)
        + f"""

## The starting strength can cost more

For the first 28 tablets in the [roflumilast study](https://clinicaltrials.gov/study/NCT02165826?tab=results), using the 250 instead of the 500 microgram presentation works out to **USD {price(us_change, "0.01")} more** at US pharmacy acquisition rates. It works out to **GBP {price(-gb_change, "0.01")} less** using English net ingredient costs. The cost direction differs even before any patient charges. These are calculations for the published trial comparison, with one tablet per day. They assume complete use during the first four weeks, ignore pack sizes and wastage, and cannot estimate the cost per person continuing treatment. See the [12-week result](COPD.md).

## What the units change

Four 70 mg alendronate tablets at the US rate come to **{dollars("alendronate_70", 4)}**. A 100 mL bottle of the 5 mg zoledronic acid infusion comes to **{dollars("zoledronate", 100)}** before administration, testing and staff time. A 2 mL pen of the selected dupilumab product costs **{dollars("dupilumab", 2)}** at the corresponding rate. These examples show how to read the price files. The products treat different conditions.

We found English dispensing of **oral** acetylcysteine. The [UK product information](https://www.medicines.org.uk/emc/product/8576/smpc) for one 600 mg effervescent preparation describes adult mucolytic use. Trials using twice its daily amount need separate interpretation. US inhalation solutions and injectable products did not qualify as matches. The English vitamin E item leaves the isomer uncertain. A separate [US label check](AD.md) identifies a related product outside the price table. The vitamin D products establish a formulation and strength, leaving actual trial lots unknown.

## How we checked the match

We filtered the [Medicaid price file](https://data.medicaid.gov/dataset/fbb83258-11c7-47f5-8b18-5f8e79f7e704) to the specified week, presentation and rate class. All packages for each selected description and rate class had one price and unit. We normalized three-part package codes, checked dates and sample status in the [FDA directory](https://www.fda.gov/drugs/drug-approvals-and-databases/national-drug-code-directory), and required a matching package within an approved prescription application in [Drugs@FDA](https://open.fda.gov/apis/drug/drugsfda/). A directory entry alone does not show approval. Of {us_count} priced codes, {linked} met our package and application matching rules.

For each US form we retained the first matching package by normalized code without a current shortage or impending discontinuation alert in the [FDA shortage extract](https://www.accessdata.fda.gov/scripts/drugshortages/default.cfm). A missing alert proves nothing about local supplies. We verified the application, package and label set against [prescribing information](tables/labels.csv) and checked the strength and route. A generic rate category is a price classification. The lithium carbonate pricing record here links to a new drug application. The two biologic examples are specific branded products.

English data are grouped by generic equivalent presentation code. Costs based on a single item are fragile. Contains [NHS Business Services Authority Prescription Cost Analysis](https://opendata.nhsbsa.net/dataset/prescription-cost-analysis-pca-monthly-data) information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

[Matched forms](forms.csv) · [US package codes and applications](tables/us.csv) · [English quantities and totals](tables/england.csv) · [Input dates and digests](markets.csv) · [Matching code](market.py)
"""
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    text = render()
    path = HERE / "ACCESS.md"
    if p.parse_args().check:
        if path.read_text() != text:
            raise SystemExit("Access report out of date")
    else:
        path.write_text(text)
