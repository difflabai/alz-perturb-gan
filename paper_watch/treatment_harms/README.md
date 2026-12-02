# Can we reduce harm and keep what makes an Alzheimer’s drug useful?

**For an existing treatment, yes, a specific harm can sometimes be reduced. For our leading experimental drug, efavirenz, we found a difference between drugs that the original screen missed, and a specific harm to test.** The distinction matters if the goal is preserving memory and everyday independence.

## What the evidence changes

| Treatment decision | Observed result | Decision |
| --- | --- | --- |
| **Can a different formulation spare patients a side effect?** | In mild-to-moderate Alzheimer’s, a rivastigmine patch produced about **16 fewer cases of nausea and 11 fewer cases of vomiting per 100 people** than capsules over 24 weeks. Both formulations showed a cognitive benefit versus placebo. In a second trial the patch increased local itching, and the comparison narrowly missed its limit for acceptable cognitive loss. | A reference case for reducing particular harms. Track daily function, discontinuations and new adverse effects alongside the symptom that improves. [Clinical comparisons](CLINICAL.md#rivastigmine-improved-stomach-tolerability) |
| **Can starting more gradually reduce a serious type of injury?** | With donanemab, modified titration reduced MRI-detected swelling or fluid accumulation from **24 to 14 per 100** at 24 weeks. Plaque removal was similar. The two schedules were never compared on change in daily function in that trial. | Count the imaging benefit. Credit the slower functional decline to the separate trial of the original regimen. [Patient outcomes and imaging events](CLINICAL.md#donanemab-reduced-one-brain-imaging-complication) |
| **Does efavirenz spare another brain cell while changing tau?** | At the point where each drug halved the same neuronal tau marker, astrocytes retained about **92% of control ATP with efavirenz, 44% with atorvastatin and 14% with simvastatin**. Efavirenz required the highest culture concentration. | Keep efavirenz as a research lead. Pair measures of neuronal connections and activity with the concentration of the drug **and** its breakdown product. ATP and altered cholesterol turnover cannot establish preserved function. [Cell measurements, human exposure and mitigation options](EFAVIRENZ.md) |
| **Is another network pick ready to advance?** | Quetiapine made developing human neurons grow longer branches, yet an Alzheimer’s agitation trial found worse cognition in the assessable subgroup. Opipramol also promoted neurite growth, with protection of injured neurons and free brain exposure still unknown. Among the 13 repeat tau hits, six passed again in selected later data. Berberine was one of those six and was independently cytotoxic to human neurons. | Use quetiapine and berberine to check for misleading positive results. Opipramol has an exploratory cell question. No additional drug cleared the functional and exposure requirements in this review. [All 50 network picks](NETWORK_SHORTLIST.md) · [All 13 repeat hits](REPEAT_HITS.md) |

![Fewer patients reported nausea and vomiting on the rivastigmine patch, and fewer showed swelling on MRI with modified donanemab titration. Other differences are uncertain.](clinical_harms.png)

## Why efavirenz remains an open decision

Astrocytes help neurons function. The cell experiment suggests that different ways of changing cholesterol metabolism can lower the same tau signal while having very different effects on astrocytes. The unanswered question is what happens to connections between neurons once the body has processed the drug. One efavirenz breakdown product can activate the target enzyme and can injure the structures that receive signals. Reducing that product could reduce either effect. Human studies at HIV doses also show that lowering the parent drug need not lower the measured metabolite in parallel. [Mechanistic and human evidence](EFAVIRENZ.md)

The next useful outcome would be an exposure measured in people with Alzheimer’s at which the parent and metabolite together **preserve neuronal connections and electrical activity across independent donors**. The Amsterdam trial can test whether a cholesterol product rises after treatment. Its public protocol does not specify separate measurements of this metabolite. A favorable biomarker result would leave the protection and safety question open. There is currently no demonstrated efavirenz regimen that preserves memory or independence in people with Alzheimer’s. [Frozen trial prediction](../functional_rescue/EFAVIRENZ.md#a-prediction-recorded-before-a-public-result) · [Exposure and functional decision](EFAVIRENZ.md#what-would-justify-advancing-this-drug)

## Scope and reproduction

The review followed six branches covering human exposure and experimental mitigations for efavirenz, established symptomatic treatments, the 13 repeat hits, the 50 network picks, disease-modifying treatment and independent verification. One drug was both a repeat hit and a network pick, giving 62 distinct screened compounds. The registry review covered 3,431 interventional studies returned by the Alzheimer’s condition query on 2 December 2026. Indication, active intervention, comparator and relevant outcomes were checked for named matches. Some compounds remain unadjudicated. Unknown evidence has not been counted as a negative result. [Search scope and compound ledger](NETWORK_SHORTLIST.md) · [Comparison method](METHOD.md)

Recalculate the published event-rate differences with Python 3.11. The second command reads the published vector figure and verifies its PDF checksum. It requires NumPy and Poppler's `pdftocairo`. Run from this directory.

```sh
python compare.py
curl -fL https://pmc-oa-opendata.s3.amazonaws.com/PMC6414424.1/mmc5.pdf -o /tmp/alz-cholesterol-study.pdf
python cholesterol_curves.py /tmp/alz-cholesterol-study.pdf
```

Regenerate the clinical figure with `python plot.py` using Matplotlib. The retained data include [trial event counts](event_counts.json), [absolute differences and 95% intervals](risk_differences.json) and [the values interpolated from the fitted curves](cholesterol_curves.json). The risk calculations use independent-group pointwise intervals. The curves have no replicate-level uncertainty estimate in this extraction.
