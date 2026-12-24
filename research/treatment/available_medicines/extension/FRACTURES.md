# What happens when we count people with low-trauma fractures?

[Wider search](README.md) · [Established treatment comparisons](../BONE.md) · [Counts](supplement.csv) · [Products](PRODUCTS.md)

**Keep alendronate and zoledronic acid as the practical references in their respective high-risk settings.** Vitamin K1 produced a secondary signal for fractures of any cause. It did not establish prevention of low-trauma fractures in high-risk patients. Vitamin K2, creatine and combinations with vitamin D answer different questions.

## Vitamin K1 reached the bloodstream

The [ECKO trial](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.0050196) compared 5 mg phylloquinone daily with placebo in postmenopausal women with osteopenia, mean age 59. It excluded osteoporosis and prior fragility fracture after age 40. Both groups also received calcium and vitamin D to reach similar total intake targets. The investigators excluded three inadvertently randomized women. The analysis included 217 vs 223. Only earlier entrants could join the extension beyond two years. Of those, 121 vs 140 consented. Follow-up extended to a maximum of four years.

At two years serum K1 averaged 22.6 vs 2.0 nmol/L. The fraction of undercarboxylated osteocalcin fell. This makes lack of biochemical exposure an unlikely explanation for the negative bone density results. The trial did not establish an association between serum K1 level and fractures. The [archived trial record](history/README.md) distinguishes the original question about fragility fractures from the broader secondary outcome entered later.

| What was counted | K1 vs placebo | Difference per 100 women (95% interval) |
|---|---:|---:|
| All confirmed clinical fracture **events** | 11 vs 21 | Multiple events can occur in one person |
| Women with one or more clinical fractures | 9/217 vs 20/223 | −4.82 (−9.71 to −0.12) |
| Clinical low-trauma fracture **events** | 6 vs 11 | Subset of clinical fractures |
| Women with one or more low-trauma fractures | 4/217 vs 10/223 | −2.64 (−6.39 to +0.82) |
| Women with any serious adverse event | 15/217 vs 25/223 | −4.30 (−9.81 to +1.15) |

The crude differences use the original analysis groups over variable observation time. The reported clinical fracture hazard ratio was 0.41 (0.15–1.18) at two years and 0.45 (0.20–0.98) at four. In a [sensitivity test](sensitivity.csv), changing just one additional treated woman from no fracture to a fracture gives −4.36 per 100 (−9.30 to +0.43). That change is hypothetical. There was no clear protective signal on vertebral imaging either.

### The registry and manuscript disagree on both primary tests

The [registry](https://clinicaltrials.gov/study/NCT00150969?tab=results) records a two-sided t test with P below 0.05 for each density endpoint. The published intervals cover zero. What do the actual means, group sizes and SDs allow?

| Two-year change | K1, mean (SD) | Placebo, mean (SD) | Difference in percentage points | Approximate P from the numbers | Paper P |
|---|---:|---:|---:|---:|---:|
| Lumbar spine | −1.28% (3.5) | −1.22% (3.0) | −0.06 | 0.847 | 0.84 |
| Total hip | −0.69% (2.8) | −0.88% (3.2) | +0.19 | 0.507 | 0.51 |

Divide the difference by the square root of the sum of the two sampling variances. Even rounding both means away from each other and the SDs down to their most favorable last digits leaves absolute test statistics below 0.72 in this independent-arm calculation. The registry significance fields cannot be used literally for these comparisons. [Recalculation](density.csv) · [Code](../sensitivity.py) · [Correction concerning acknowledgments](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.0050247)

**Decision.** The relevant confirmation would be a clinical fracture trial with verified K1 exposure in people at genuinely high fragility risk, appropriate background care, ascertainment of falls, comparable observation time and formal review of anticoagulant interactions. A [100 microgram supplement](https://dsld.od.nih.gov/label/332793) supplies one fiftieth of the studied amount per serving. The [US 5 mg prescription tablet](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=68701a07-2921-4443-bff3-76e261a9eb18) is a coagulation medicine, costing $11.17 per tablet in the acquisition data. Vitamin K can materially change anticoagulation with warfarin. [NIH](https://ods.od.nih.gov/factsheets/VitaminK-HealthProfessional/)

## Vitamin K2 has separate evidence

* **Menatetrenone (MK-4) vs alfacalcidol.** In a [Chinese study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3890406/), 45 mg daily was compared with an active vitamin D analogue. Both groups received calcium. Among protocol completers there were 2/108 vs 4/105 with new fractures at one year (−1.96 per 100, −7.70 to +3.24). Falls occurred in 13/108 vs 10/105 (+2.51, −6.12 to +11.12). Ascertainment included spinal imaging. The fracture definition differs from the ECKO clinical outcome.
* **Participant accounting is unresolved.** The [registry flow](https://clinicaltrials.gov/study/NCT00165698?tab=results) lists 120 per arm starting, 112 vs 105 completing, and 2 vs 10 withdrawals coded as adverse events. The manuscript describes 118 per group, 108 vs 105 completing and 4 vs 8 adverse-event withdrawals. The fracture analysis denominators agree. We made no comparative tolerability claim from the conflicting flow data.
* **Menatetrenone added to calcium.** The [larger Japanese OF trial](https://pubmed.ncbi.nlm.nih.gov/19082528/) randomized 4,378 women. It was open label with blinded assessment. There was no clear reduction in the primary vertebral outcome over 36 months or the secondary clinical fracture incidence over 48 months. Subgroup effects in severe osteoporosis need independent confirmation. A [Japanese monograph](https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/170033_3160002M2028_1_15) identifies a 15 mg capsule. Over-the-counter MK-7 is a different molecule.
* **Why we avoided a pooled claim.** A [review correction](https://pubmed.ncbi.nlm.nih.gov/32965511/) addresses concerns about the Yamaguchi Osteoporosis Prevention Study. Do not transfer those concerns automatically to unrelated trials. Individual findings above are traced separately.

## What else did the wider search add?

| Option | Check against patient outcomes |
|---|---|
| **Calcium with vitamin D in the community** | [OSTPRE](https://pubmed.ncbi.nlm.nih.gov/20200964/) randomized 3,432 women aged 65–71. The analysis included 3,195. Any fracture had an adjusted hazard ratio of 0.83 (0.61–1.12) vs no placebo treatment. The group and baseline risk differ from the [residential-care study](../BONE.md). A [different registration](https://clinicaltrials.gov/study/NCT00352170) links a [cancer report](https://pubmed.ncbi.nlm.nih.gov/17556697/). That paper alone cannot establish the fracture result. |
| **Creatine with exercise** | [237 women](https://pmc.ncbi.nlm.nih.gov/articles/PMC10487398/) were assigned to creatine or placebo with exercise. Through three years there were four reported fractures per group and 30 vs 19 falls. These are totals. Preserve the distinction between changes in bone geometry and fewer fractures. |
| **Raloxifene** | In [MORE](https://pubmed.ncbi.nlm.nih.gov/10517716/), vertebral fractures on evaluable films occurred in 6.6% on 60 mg vs 10.1% on placebo. Across both doses the nonvertebral risk ratio was 0.9 (0.8–1.1) and venous thromboembolism risk ratio 3.1 (1.5–6.2). The [correction](https://jamanetwork.com/journals/jama/fullarticle/192169) changes 120 mg estimates and table denominators. The [US label](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=e6be5b1d-757d-4bab-ad6a-c421960a104d) includes major vascular warnings. |
| **Tibolone** | [LIFT](https://www.nejm.org/doi/full/10.1056/NEJMoa0800743) tested 1.25 mg in older women. Nonvertebral fracture hazard ratio 0.74 (0.58–0.93), stroke hazard ratio 2.19 (1.14–4.23). The trial stopped early. The [full table](https://pmc.ncbi.nlm.nih.gov/articles/PMC3684062/#T2) separates 122 vs 166 fracture events from the rates of 19.5 vs 26.3 per 1,000 person-years. The abstract attaches rate units to the event totals. Use the table. The English price record is for a different strength. |
| **Minodronate** | [A Japanese trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC2708326/) found a large effect on vertebral imaging at two years, estimated 10.4% vs 24.0%. Clinical nonvertebral fractures at six sites occurred in 2.7% vs 3.5% with no clear difference. [Japanese 1 mg product](https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/530169_3999026F1107_1_06) |
| **Eldecalcitol** | [Compared with alfacalcidol](https://pubmed.ncbi.nlm.nih.gov/21784190/), vertebral fracture incidence was 13.4% vs 17.5%. The hazard ratio 0.74 used a prespecified **90%** interval (0.56–0.97). The wrist finding was retrospective. High serum and urinary calcium were more common. [Japanese product](https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/450045_3112006M1022_1_12) |

These studies vary in treatment history, baseline risk, observation time and outcome definition. No comparison among different trials can identify the best agent for an individual.
