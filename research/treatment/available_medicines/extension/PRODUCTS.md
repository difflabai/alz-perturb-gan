# What could actually be obtained?

[Wider search](README.md) · [First 34 forms](../ACCESS.md) · [Sources and dates](../markets.csv)

We found **52 distinct formulations** with linked US pharmacy or English dispensing records across the two searches. **35** had records in both. The 87 price rows include different strengths of the same drug. The second search added 18 forms. We also checked labels in other jurisdictions and ten US supplement declarations. Those are separate from the price count.

## Second set of marketed presentations

The US amounts are [national average pharmacy acquisition costs](https://www.medicaid.gov/medicaid/prescription-drugs/pharmacy-pricing) on 23 December 2026. A linked ingredient opens a matching US prescription label. For England, October 2026 net ingredient cost is divided by quantity dispensed. Items are prescription entries. No column shows patient charges, indication, unique patients or the full cost of care. A blank match gives no information about availability elsewhere.

| Ingredient | Presentation | US pharmacy | English net ingredient cost | English items |
|---|---|---:|---:|---:|
| [Losartan](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=1ae817aa-5221-4387-a457-306785140741) | 100 mg tablet | $0.04506 / each | £0.0347 / tablet | 452,629 |
| [Phytonadione (vitamin K1)](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=68701a07-2921-4443-bff3-76e261a9eb18) | 5 mg tablet | $11.17120 / each | — | — |
| Melatonin | 2 mg modified-release tablet | — | £0.1181 / tablet | 198,701 |
| Nicotine | 21 mg per 24 hours patch | — | £1.6141 / patch | 3,348 |
| [Cilostazol](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=a6292311-9cb2-49ff-b8bf-12e2dbd196cd) | 50 mg tablet | $0.11787 / each | £0.6306 / tablet | 148 |
| [Cilostazol](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=a6292311-9cb2-49ff-b8bf-12e2dbd196cd) | 100 mg tablet | $0.11733 / each | £1.0102 / tablet | 558 |
| [Raloxifene](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=e6be5b1d-757d-4bab-ad6a-c421960a104d) | 60 mg tablet | $0.21735 / each | £0.1814 / tablet | 2,440 |
| [Rasagiline](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=e802c83c-e581-4a11-b83d-1df47120078d) | 1 mg tablet | $0.94444 / each | £0.0900 / tablet | 16,001 |
| [Riluzole](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=dd432c13-389e-46b3-8891-0cf1a58800ff) | 50 mg tablet | $0.30673 / each | £4.2597 / tablet | 1,417 |
| Amoxicillin and clavulanic acid | 500 mg and 125 mg tablet | — | £0.1721 / tablet | 99,000 |
| Alfacalcidol | 250 nanogram capsule | — | £0.0839 / capsule | 35,613 |
| [Rotigotine](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=939e28c5-f3a9-42c0-9a2d-8d471d82a6e0) | 2 mg per 24 hours patch | $28.24246 / each | £2.8964 / patch | 3,082 |
| [Rotigotine](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=939e28c5-f3a9-42c0-9a2d-8d471d82a6e0) | 4 mg per 24 hours patch | $28.25082 / each | £4.4173 / patch | 2,736 |
| Sodium benzoate | 500 mg tablet | — | £2.6758 / tablet | 4 |
| [Doxycycline](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=4ec4c8ca-ce83-4948-8626-21eb82ae5c19) | 100 mg capsule (hyclate in US row) | $0.11232 / each | £0.0927 / capsule | 353,387 |
| [Moxifloxacin](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=f34c08e6-fe74-4de3-9e36-a82c3c1c183b) | 400 mg tablet | $1.44175 / each | £2.1980 / tablet | 288 |
| Tibolone | 2.5 mg tablet | — | £0.2076 / tablet | 13,029 |
| Prednisolone | 5 mg tablet | — | £0.0340 / tablet | 376,047 |

* **Access varies widely.** The same strength can have different costs and coverage. Among US products a 4 mg rotigotine patch cost $28.25 and a 100 mg losartan tablet about $0.045 per unit to pharmacies. These drugs were tested for different conditions. Cost alone gives no reason to use either.
* **Narrow comparisons.** The combination antibiotic is represented only in England because the US matching rule requires a single ingredient. The English nicotine patch lists a 24-hour system. The memory trial tested waking-hour exposure. The tibolone tablet is twice the strength used in LIFT. The prednisolone tablet verifies supply of the ingredient. It does not establish comparability with a trial course or intravenous steroid.
* **Audit trail.** We linked 102 of 137 priced US package codes in the second set to current packages, applications and prescribing information for the selected forms. Only one example package per form is displayed. [Forms](forms.csv) · [US joins](us.csv) · [Labels](labels.csv) · [English aggregates](england.csv) · [Methods and limitations](../METHODS.md)

Contains [NHS Business Services Authority Prescription Cost Analysis](https://opendata.nhsbsa.net/dataset/prescription-cost-analysis-pca-monthly-data) information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

## What a supplement label can and cannot verify

The [NIH Dietary Supplement Label Database](https://ods.od.nih.gov/research/Dietary_Supplement_Label_Database.aspx) records label text. We selected example US entries without an off-market flag in the [API](https://dsld.od.nih.gov/api-guide) at retrieval. An entry date is distinct from a stock check. We did not verify current inventory, content by assay, equivalence to trial material, absorption or clinical benefit. This is a convenience sample. The amounts below are label declarations per serving. Subcomponents already count toward their parent material.

| Label | Entered | Declared serving | Selected contents |
|---|---|---|---|
| [240737](https://dsld.od.nih.gov/label/240737) | 2020-12-26 | 1 softgel | Vitamin E 450 mg |
| [276041](https://dsld.od.nih.gov/label/276041) | 2022-10-24 | 2 capsules | Algal Oil 1000 mg, Docosahexaenoic Acid 300 mg, Eicosapentaenoic Acid 150 mg |
| [283163](https://dsld.od.nih.gov/label/283163) | 2023-03-22 | 1 softgel | Docosahexaenoic Acid 500 mg, Eicosapentaenoic Acid 250 mg |
| [310462](https://dsld.od.nih.gov/label/310462) | 2024-10-24 | 2 capsules | Benfotiamine 300 mg |
| [315591](https://dsld.od.nih.gov/label/315591) | 2024-07-25 | 2 veggie capsules | Benfotiamine 300 mg |
| [322102](https://dsld.od.nih.gov/label/322102) | 2024-12-21 | 1 capsule | Nicotinamide 500 mg |
| [327282](https://dsld.od.nih.gov/label/327282) | 2025-05-21 | 1 veggie capsule | Pro-Longevity Factors Blend 700 mg, Trans-Resveratrol 500 mg, Quercetin 40 mg |
| [330070](https://dsld.od.nih.gov/label/330070) | 2025-04-24 | 1 capsule | Resveratrol 500 mg |
| [332406](https://dsld.od.nih.gov/label/332406) | 2025-07-24 | 1 capsule | Alpha Lipoic Acid 600 mg |
| [332793](https://dsld.od.nih.gov/label/332793) | 2025-05-21 | 1 caplet | Vitamin K1 100 mcg |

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
