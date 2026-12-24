"""Build the extension's price and supplement comparison from the two audits."""

import argparse
from collections import defaultdict

import access
from expanded import FOLDER
from registry import check, read_csv


def all_prices():
    new = access.read("extension/forms.csv")
    us, eng, labels = [
        access.read(f"extension/{key}.csv") for key in ("us", "england", "labels")
    ]
    first = access.read("forms.csv")
    check(not first.keys() & new.keys(), "Reused formulation")
    usa = set(access.read("tables/us.csv")) | us.keys()
    uk = set(access.read("tables/england.csv")) | eng.keys()
    check(usa | uk == first.keys() | new.keys(), "Coverage mismatch")
    return (
        "\n".join(access.price_rows(new, us, eng, labels)),
        len(usa | uk),
        len(usa & uk),
        len(usa) + len(uk),
    )


def supplement_table():
    labels = defaultdict(list)
    for r in read_csv(FOLDER / "supplements.csv"):
        labels[r["dsld"]].append(r)
    out = []
    for k, entries in labels.items():
        first = entries[0]
        n = first["units_per_serving"]
        form = first["dosage_unit"].replace("(s)", "s" if int(n) > 1 else "").lower()
        terms = [
            f"{r['ingredient']} {r['amount_per_serving']} {r['unit']}" for r in entries
        ]
        out.append(
            f"| [{k}]({first['link']}) | {first['entered']} | {n} {form} | {', '.join(terms)} |"
        )
    return "\n".join(out)


def render():
    items, total, both, n = all_prices()
    return f"""# What could actually be obtained?

[Wider search](README.md) · [First 34 forms](../ACCESS.md) · [Sources and dates](../markets.csv)

We found **{total} distinct formulations** with linked US pharmacy or English dispensing records across the two searches. **{both}** had records in both. The {n} price rows include different strengths of the same drug. The second search added 18 forms. We also checked labels in other jurisdictions and ten US supplement declarations. Those are separate from the price count.

## Second set of marketed presentations

The US amounts are [national average pharmacy acquisition costs](https://www.medicaid.gov/medicaid/prescription-drugs/pharmacy-pricing) on 23 December 2026. A linked ingredient opens a matching US prescription label. For England, October 2026 net ingredient cost is divided by quantity dispensed. Items are prescription entries. No column shows patient charges, indication, unique patients or the full cost of care. A blank match gives no information about availability elsewhere.

| Ingredient | Presentation | US pharmacy | English net ingredient cost | English items |
|---|---|---:|---:|---:|
{items}

* **Access varies widely.** The same strength can have different costs and coverage. Among US products a 4 mg rotigotine patch cost $28.25 and a 100 mg losartan tablet about $0.045 per unit to pharmacies. These drugs were tested for different conditions. Cost alone gives no reason to use either.
* **Narrow comparisons.** The combination antibiotic is represented only in England because the US matching rule requires a single ingredient. The English nicotine patch lists a 24-hour system. The memory trial tested waking-hour exposure. The tibolone tablet is twice the strength used in LIFT. The prednisolone tablet verifies supply of the ingredient. It does not establish comparability with a trial course or intravenous steroid.
* **Audit trail.** We linked 102 of 137 priced US package codes in the second set to current packages, applications and prescribing information for the selected forms. Only one example package per form is displayed. [Forms](forms.csv) · [US joins](us.csv) · [Labels](labels.csv) · [English aggregates](england.csv) · [Methods and limitations](../METHODS.md)

Contains [NHS Business Services Authority Prescription Cost Analysis](https://opendata.nhsbsa.net/dataset/prescription-cost-analysis-pca-monthly-data) information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

## What a supplement label can and cannot verify

The [NIH Dietary Supplement Label Database](https://ods.od.nih.gov/research/Dietary_Supplement_Label_Database.aspx) records label text. We selected example US entries without an off-market flag in the [API](https://dsld.od.nih.gov/api-guide) at retrieval. An entry date is distinct from a stock check. We did not verify current inventory, content by assay, equivalence to trial material, absorption or clinical benefit. This is a convenience sample. The amounts below are label declarations per serving. Subcomponents already count toward their parent material.

| Label | Entered | Declared serving | Selected contents |
|---|---|---|---|
{supplement_table()}

The [ingredient data](supplements.csv) preserve reported chemical forms and where a component sits inside a blend. Several examples matter for research.

1. **Oil weight differs from active content.** The algal example lists 1,000 mg of oil for two capsules, including 300 mg of DHA and 150 mg of EPA. The [DHA trial](https://clinicaltrials.gov/study/NCT00440050?tab=results) used about 2 g of DHA per day. The fish product is another mixture.
2. **The same number on the front can refer to different material.** One resveratrol label specifies trans-resveratrol inside a blend with additional ingredients. The other identifies a botanical source. Neither establishes the trial isomer, purity and exposure together. Both benfotiamine examples list 300 mg per two capsules. The [first trial](https://clinicaltrials.gov/study/NCT02292238?tab=results) reports 600 mg per day. The nicotinamide capsule differs from the [750 mg sustained-release tablet](https://clinicaltrials.gov/study/NCT03061474?tab=results).
3. **A high-dose trial can be far from ordinary supply.** The K1 product is labeled in micrograms and the trial used milligrams. The [vitamin E study](../AD.md) used twice the example label’s daily amount and a different capsule format. These comparisons cannot serve as instructions to increase consumption.

## Products outside the price panel

* **China.** A [Darentang listing](https://www.darentang.com.cn/zhcn/product/detail/97.html) and a [regulator list](https://www.nmpa.gov.cn/directory/web/nmpa/images/1745801434390057144.pdf#page=162) support a named Qinggongshoutao product. Pill counts per gram differ from the study registration. [Why that matters](PREVENTION.md)
* **Germany.** [Product information](https://www.fachinfo.de/fi/pdf/004435) and the [manufacturer](https://www.schwabe.de/produkte/tebonin) identify a standardized EGb 761 presentation. Its name alone does not establish that a generic ginkgo supplement has the same composition.
* **Japan.** The PMDA hosts prescribing information for [menatetrenone](https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/170033_3160002M2028_1_15), [minodronate](https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/530169_3999026F1107_1_06) and [eldecalcitol](https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/450045_3112006M1022_1_12). [Outcomes](FRACTURES.md)
* **Taiwan.** A [product certification entry](https://www.snq.org.tw/en/certification/products-and-service/hericium-erinaceus-mycelium-powder-822) describes an erinacine-enriched ingredient. It does not establish that any retail capsule matches the material in the [small Alzheimer’s trial](FUNCTION.md).

These checks allow any jurisdiction. They do not constitute a worldwide survey of licensing, supply, legality of import or price.
"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    dest = FOLDER / "PRODUCTS.md"
    if a.check:
        check(dest.read_text() == render(), "Product page changed")
    else:
        dest.write_text(render())
