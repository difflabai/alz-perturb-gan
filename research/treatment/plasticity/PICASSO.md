# The memory gain happened in the placebo group too

**Set aside zatolmilast as a short-term add-on for this population.** Among people with early clinical Alzheimer’s already taking a stable cholinesterase inhibitor, the higher dose produced a **0.2-point advantage** on delayed memory and **no difference** in daily activities at week 13. The trial gives little reason to prioritize this use of the drug. That conclusion concerns one oral formulation, patient group and follow-up period.

[PICASSO AD results](https://clinicaltrials.gov/study/NCT03817684?tab=results) · [Trial protocol](https://cdn.clinicaltrials.gov/large-docs/84/NCT03817684/Prot_002.pdf) · [Our comparison plan](PROTOCOL.md) · [All effects](scores.csv)

## What changed

The trial randomized 255 people aged 55–85. It did not require amyloid imaging. Both dose groups took BPN14770 capsules twice daily. The study tested a [PDE4D modulator](https://pubmed.ncbi.nlm.nih.gov/30131563/). An experimental change in synaptic signaling would matter if the same patients also retained more memory and everyday independence.

| Week 13 adjusted group results | Placebo | 25 mg | 10 mg | Better direction |
| --- | ---: | ---: | ---: | --- |
| Delayed memory change (RBANS DMI), primary | +9.7 | +9.9 | +10.1 | Higher |
| Total cognition change (RBANS) | +5.4 | +5.2 | +4.5 | Higher |
| Everyday activities change (ADCS-ADL) | +1.5 | +1.5 | +1.1 | Higher |
| MMSE change | +0.8 | +0.8 | +0.7 | Higher |
| CDR Sum of Boxes change | +0.19 | −0.05 | +0.25 | Lower |
| Clinical impression (CGI-I), end score | 3.4 | 3.3 | 3.5 | Lower |

The [analysis plan](https://cdn.clinicaltrials.gov/large-docs/84/NCT03817684/SAP_003.pdf#page=31) specifies a first test at 25 mg. Only a successful primary comparison allows the 10 mg test, and secondary analyses depend on their respective primary results. The posted record provides adjusted means and standard errors, with no direct test of the contrasts. We cannot establish that the first test passed. The lower dose and small higher-dose CDR difference are descriptive. Improvement within an arm can include repeat testing and other effects shared with placebo. The separate group means cannot identify individual responders in both domains.

### How large an effect is compatible with the summaries?

Assuming uncorrelated adjusted arm estimates for illustration gives approximate 95% intervals of **−4.37 to +4.77** for the 0.2-point memory difference and **−1.48 to +1.48** for the zero daily activities difference at 25 mg. The corresponding 10 mg differences are +0.4 (−4.23 to +5.03) and −0.4 (−1.90 to +1.10).

The [mixed model](https://cdn.clinicaltrials.gov/large-docs/84/NCT03817684/SAP_003.pdf#page=23) shares covariates. Its contrast covariance and degrees of freedom are missing. As a sensitivity check, the largest possible standard error for a difference is the sum of the two marginal errors. Even using that sum, outward rounding of all four displayed numbers and a normal multiplier of 1.96 gives an upper end of **6.79** for higher-dose delayed memory. The trial was [designed around 7.15 points](https://cdn.clinicaltrials.gov/large-docs/84/NCT03817684/SAP_003.pdf#page=11). That planning assumption says nothing about the smallest change a person values. Smaller effects remain possible. This calculation cannot reproduce the prespecified test or control for missing outcomes.

### Follow-up and harms

* [Participant flow](flow.csv) shows 251 received at least one dose, 250 were in the modified intention-to-treat analysis and 242 completed. Six of 85 assigned the higher dose did not complete, compared with five of 84 at the lower dose and two of 86 on placebo. Reasons are absent from the posted flow. The analysis count does not guarantee a final visit.
* No deaths were recorded. Two people in each arm experienced a serious event. The study is too small to establish similar safety.
* [Reported nonserious events](risks.csv) involved 11/85 at 25 mg and 9/80 at 10 mg versus 3/86 on placebo. The higher-dose difference was +9.5 percentage points (unadjusted Newcombe 95% interval +1.1 to +18.5). Nausea affected 5, 4 and 0 people, respectively. Diarrhea affected 6, 5 and 3. The record reports a 5% threshold and nonsystematic collection. These exploratory comparisons do not capture every harm. We used affected people, without adding event counts.

The reason to test this pathway came from [partial preservation of firing with rolipram in amyloid-challenged cells](../../../paper_watch/functional_rescue/README.md). An effect of a different compound in a cell assay cannot establish effective human brain exposure or outweigh this trial. For another drug in this family we would first look for evidence of target engagement at a tolerable exposure and a placebo comparison measuring memory and daily function together.

## Reproduce

Run `python3 -B picasso.py "$DATA"` then `python3 -B -m unittest test_picasso` in this folder. The first command verifies the 18 February 2025 [registry version](https://clinicaltrials.gov/api/v2/studies/NCT03817684) against a SHA-256 in [picasso.py](picasso.py). It retrieves it into `$DATA/plasticity` when absent. Add `--write` to the first command to regenerate the three tables. A later registry version requires review. The tests check group identity, denominators, score direction, covariance sensitivity, displayed precision and zero events.
