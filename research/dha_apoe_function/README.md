# Does APOE ε4 identify who needs high-dose DHA to preserve memory?

Two grams of oral DHA per day raised the spinal-fluid DHA-to-arachidonic-acid ratio in older adults with low DHA intake and dementia risk factors. The increase was similar in APOE ε4 carriers and noncarriers. Over two years, the randomized difference in overall cognition was **+0.09 RBANS points (95% CI −2.21 to +2.39)**. The result gives no basis for selecting this supplement by APOE status to preserve memory or independence. A prior trial in symptomatic Alzheimer’s disease found a noncarrier signal on two cognitive measures, without accompanying benefit in daily activities. [PreventE4](https://pmc.ncbi.nlm.nih.gov/articles/PMC13347776/) · [ADCS DHA trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC3259852/)

![Brain-fluid exposure forecasts and cognitive contrasts on DHA](dha_outcomes.png)

The left panel uses the observed noncarrier biochemical contrast to forecast the carrier contrast. The green cognitive interval is the trial’s published 95% interval. The gray domain bars are approximate conservative intervals from the published arm-specific limits allowing unknown covariance. Positive cognitive differences favor DHA. [Domain means and intervals](prevent_outcomes.csv) · [Contrast calculations](domain_contrasts.csv)

## What reached the central nervous system?

PreventE4 randomized 365 people aged 55–80 with DHA intake below 200 mg/day and at least one dementia risk factor. Participants chose whether they were willing to undergo lumbar puncture before randomization. The active group received five capsules totaling 2 g of DHA daily; the comparator received corn and soybean oil. The primary endpoint was the six-month spinal-fluid DHA/AA ratio, an exposure measure. Hippocampal volume was secondary and cognition exploratory. Dementia incidence and preservation of independent living were not trial endpoints. [Trial registration](https://clinicaltrials.gov/study/NCT03613844) · [Protocol and results](https://pmc.ncbi.nlm.nih.gov/articles/PMC13347776/)

| Change in DHA/AA | DHA | Placebo | Active minus placebo |
|---|---:|---:|---:|
| Spinal fluid, six months, all | +0.17 | −0.02 | +0.19 (published 95% CI +0.16 to +0.21) |
| Spinal fluid, ε4 carriers | +0.17 | −0.02 | +0.19 |
| Spinal fluid, noncarriers | +0.17 | −0.01 | +0.18 |
| Plasma, six months, all | +0.49 | −0.007 | +0.497 |
| Red blood cells, 24 months, all | +0.46 | +0.01 | +0.45 |

The genotype interaction for spinal-fluid response had P=0.71. The trial was designed around a 50% smaller effect in carriers. For that specific question the estimated carrier effect minus half the noncarrier effect was +0.10. Under a joint normal approximation, its conservative interval is **+0.011 to +0.187** after allowing for rounding and arbitrary covariance between published arm estimates. For a single linear contrast its standard error cannot exceed the sum of the absolute weighted marginal standard errors. Using each reported lower or upper interval limit in the unfavorable direction and allowing half a unit of its last printed digit gives the interval above. Inverting these bounds gives an approximate carrier-to-noncarrier response ratio range of 0.54 to 1.99. A halving of response is difficult to reconcile with the data under the trial model. Smaller differences and effects among people with unmeasured outcomes remain possible. This calculation applies to the DHA/AA ratio in cerebrospinal fluid and has no cognitive dose threshold attached. [Subgroup estimates](prevent_outcomes.csv) · [Calculation](half_response.csv)

**How many people had paired measurements?** Among 181 randomized in the lumbar-puncture group, 167 contributed a baseline measurement, a six-month measurement, or both. There were 119 six-month measurements and **113 complete pairs**. The 86 active participants in the analysis included 81 measured at baseline and 61 at six months, yielding 56 pairs. The corresponding placebo counts were 81, 80 and 58, yielding 57 pairs. Thus 62.4% of the randomized lumbar-puncture group contributed a directly observed within-person change. The adjusted model used a larger set. Figure 2 also places the lower quartile of the plotted active change above zero in both genotypes, around +0.13. In noncarriers it exceeded the highest plotted placebo value even after allowing two pixels of uncertainty per reading. Quartiles and overplotted outliers cannot give an exact individual responder count. [Visit accounting](csf_coverage.csv) · [Original distribution figure](https://pmc-oa-opendata.s3.amazonaws.com/PMC13347776.1/gr2.jpg) · [Image readings](boxplot_bounds.csv)

## What changed in memory and function?

The RBANS is an age-adjusted cognitive index with a normative SD of 15 points. The estimated total score rose 2.76 points on DHA and 2.67 on placebo. The treatment contrast was +0.006 normative SD (95% CI −0.147 to +0.159). The trial model’s interval excludes either a three-point mean benefit or a three-point mean harm on the total score. Three points is an illustrative 0.2 SD margin. A change of that size has not been established here as an individual responder threshold.

| RBANS outcome at two years | All participants, active minus placebo | ε4 carriers | Noncarriers |
|---|---:|---:|---:|
| Total | +0.09 | −0.82 | +1.27 |
| Immediate memory | −1.16 | −0.04 | −1.49 |
| Delayed memory | −1.78 | −1.00 | −2.28 |
| Attention | +2.50 | +1.59 | +3.54 |
| Language | −0.63 | −0.71 | −0.23 |
| Visuospatial ability | +1.21 | −2.47 | +4.42 |

Domain and subgroup estimates are exploratory and correlated. The overall treatment comparison showed no improvement in total cognition, with no evidence of modification by APOE status. Hippocampal volume differences were −7.77 mm³ on the left (95% CI −33.83 to +18.29) and +10.75 mm³ on the right (−13.75 to +35.26). The red-cell omega-3 index rose by 5.97 percentage points more on DHA. Neither systemic exposure nor the tissue-volume measurements establish memory preservation. [Clinical and imaging estimates](domain_contrasts.csv) · [Trial publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC13347776/)

**Retention affects interpretation.** The cognitive analysis counted 364 people with a baseline or follow-up score, while only 225 of 365 completed the trial (116/182 active and 109/183 placebo). The supplement does not give arm-specific counts of paired 24-month RBANS scores. People who withdrew started nearly ten points lower on average than completers, 88.6 versus 98.3. Hispanic participants accounted for 51% of withdrawals and 32% of completers. Many visits were disrupted by the pandemic. Higher baseline risk among people who left makes the model’s missing-outcome assumption consequential. The flow diagram records genotype as classified at enrollment; the supplement reports the corrected analysis genotype. [Completion and baseline comparison](baseline_retention.csv) · [Flow diagram](https://pmc-oa-opendata.s3.amazonaws.com/PMC13347776.1/gr1.jpg)

For an illustrative sensitivity, suppose completers supplied the two-year cognitive endpoint and the one death per arm preceded that visit. Among possible survivors, 65/181 active and 73/182 placebo would then have missing outcomes. Relative to the fitted model, if these missing active participants averaged 3.83 points better than expected and the missing placebo participants averaged 3.83 points worse, the treatment difference would reach +3. Reversing the pattern by 4.06 points would take it to −3. These are departures from the model-based estimate, not reconstructed participant scores. Exact visit-specific tipping points require the missing visit counts. No score is assigned to anyone who died. [Sensitivity calculation](cognitive_sensitivity.csv)

Among 181 people per arm in the safety analysis, 73 active and 74 placebo recipients experienced an adverse event; 5 and 13, respectively, experienced a serious event. One person died in each group. No serious event was attributed to study treatment. Few events and substantial attrition limit precision about uncommon harms. [Reported safety counts](prevent_safety.csv)

## Could the pilot identify whom to prioritize?

The earlier six-month randomized pilot assigned 33 at-risk older adults to DHA or placebo with the same background B-vitamin supplementation. The pilot dose was 2,152 mg/day. We extracted all 26 individual CSF DHA changes from the vector markers in Figure 2a. The four treatment-by-genotype cells contained 7, 6, 6 and 7 people. Horizontal staggering in the original plot preserves tied measurements. The extraction counts match the reported 26 paired lumbar punctures. The supplementary fatty-acid tables label 14 placebo and 15 active participants and should not be used as counts of paired plotted participants. [Pilot and source figure](https://pmc.ncbi.nlm.nih.gov/articles/PMC7502665/) · [Extracted observations](pilot_points.csv) · [Independent raster check](pilot_raster.csv)

The raw pilot treatment effect on CSF DHA concentration was +0.0850 µg/mL in noncarriers and +0.0712 in carriers, ratio 0.84 (stratified participant-bootstrap 95% interval 0.41–1.34). The pilot also reported a pooled CSF DHA/AA effect of +0.27 and plasma effect of +0.63. Transferring the ratio of genotype effects from concentration to DHA/AA requires an assumption about AA. We locked that coefficient before scoring the larger trial. The known published trial headlines are disclosed in the protocol. [Protocol](PROTOCOL.md) · [Frozen numerical forecasts](https://github.com/difflabai/alz-perturb-gan/tree/8cf5dfb3ded381da876dfc45e0f0b98f6333d2ce/research/dha_apoe_function)

| Method | Predicted carrier / noncarrier effect | Predicted carrier DHA/AA effect given +0.18 in noncarriers | Absolute error vs +0.19 |
|---|---:|---:|---:|
| ParticleGAN primary | 0.876 | +0.158 | 0.032 |
| ParticleGAN challenger | 0.835 | +0.150 | 0.040 |
| Raw pilot group means | 0.837 | +0.151 | 0.039 |
| Same treatment effect by genotype | 1.000 | +0.180 | 0.010 |
| Equal treatment arms | Undefined | 0.000 | 0.190 |

The primary model also shrank the absolute source concentration effects to +0.0320 µg/mL in noncarriers and +0.0280 in carriers. The independent test concerns the normalized genotype effect only. The empirical normalized interaction was −0.177 in the pilot versus +0.054 in the larger trial, from rounded means. The primary predicted −0.133. Modest measurement differences, few training observations and one external contrast limit generalization. The shared ALZ Unified v17 primary and challenger both used PyPI ParticleGAN 0.16.2, seeds 22 and 251, three training checkpoints, and two draws of 4,096 samples per group. Additional draws do not increase the donor or patient count. [All checkpoints and errors](forecast_errors.csv) · [Source uncertainty](source_bootstrap.csv)

The source ratio-of-means approximation, allowing both DHA and AA to change, predicted pooled effects of +0.264 in CSF and +0.601 in plasma. Holding AA at baseline gave +0.211 and +0.432; external values were +0.190 and approximately +0.497. These assumptions change prediction error without changing the observed treatment decision. The directly reported pilot effects (+0.27 and +0.63) also overestimated the external magnitudes. [Lipid components](lipid_forecasts.csv) · [All pooled predictions](pooled_lipid_errors.csv)

## Does another trial support memory or daily independence?

In **ADCS**, 402 people with mild-to-moderate Alzheimer’s disease were randomized to 2 g/day DHA or placebo; 295 completed 18 months. Mean ADAS-cog deterioration was 7.98 versus 8.27 points (P=0.41) and CDR sum-of-boxes worsening was 2.87 versus 2.93 (P=0.68). Daily activities declined 11.51 versus 10.43 points (P=0.38). In a planned exploratory subgroup, noncarriers with cognitive measurements had mean ADAS-cog worsening of 6.23 (61 active) versus 10.11 (48 placebo), nominal P=0.03. MMSE also favored DHA in noncarriers, but daily function, global progression and brain atrophy did not confirm the signal. Multiple comparisons and the absence of replication in the same population limit its use for selecting treatment. Adverse events occurred in 214/238 versus 144/164. Investigators added INR monitoring after three participants taking warfarin had subtherapeutic values. [ADCS publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC3259852/)

**Source discrepancy.** The ADCS registry assigns the two published mean values to the opposite arms for ADAS-cog, CDR sum of boxes and neuropsychiatric symptoms. The daily-activity row agrees with the paper. We preserve both readings and use the publication’s explicit assignment, mixed-model P values and figure. The directions of small estimates change with the source; the overall clinical conclusion is the same. [Registry](https://clinicaltrials.gov/study/NCT00440050?tab=results) · [Four-row comparison](adcs_source_check.csv)

In **OmegAD**, 204 people with established AD on stable cholinesterase inhibitor treatment were randomized to 1.7 g DHA plus 0.6 g EPA or placebo. Among 174 completers there was no overall benefit on MMSE or ADAS-cog during the six-month controlled period. A subgroup of 32 with very mild impairment (MMSE above 27) had a nominal MMSE signal, selected by severity rather than APOE status. The functional follow-up found no overall gain in activities of daily living. The later open-treatment period cannot isolate randomized persistence. [OmegAD cognitive outcomes](https://pubmed.ncbi.nlm.nih.gov/17030655/) · [OmegAD daily function](https://pubmed.ncbi.nlm.nih.gov/17582225/)

Two further randomized comparisons put the negative findings in context. In **MIDAS**, 485 older adults selected for relatively poor baseline memory had 1.63 fewer errors on a prespecified paired-associate learning task after 24 weeks on 900 mg/day DHA (95% CI 0.14–3.10 fewer). In **MAPT**, among older adults at risk of cognitive decline, a three-year DHA-plus-EPA regimen alone yielded a composite cognitive difference of +0.011 (95% CI −0.081 to +0.103). A short-term result on a specific learning task does not establish preserved daily independence or a lower incidence of dementia. These contextual comparisons were selected after the main analysis. [MIDAS](https://pubmed.ncbi.nlm.nih.gov/20434961/) · [MAPT](https://pubmed.ncbi.nlm.nih.gov/28359749/)

## Reproduction

Run from this directory with the project ALZ Python environment, Poppler’s pdftocairo, NumPy, PyTorch, Pillow, Matplotlib and lxml. Each command compares against the committed outputs. Add the write flag to regenerate them. The four fits compare the installed ParticleGAN sources to the latest published PyPI wheel and verify the exact shared ALZ formulation.

```bash
python -B source.py
for variant in primary challenger; do
  for seed in 22 251; do
    python -B fit.py "$variant" "$seed"
  done
done
python -B forecast.py
python -B evaluate.py
python -B domains.py
python -B audit.py
python -B figure.py
```
