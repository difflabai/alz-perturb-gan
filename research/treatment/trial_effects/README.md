# Cognition, everyday function and the limits of a positive trial endpoint

[Every fixed contrast and serious event count](TRIALS.md) · [Treatment and population](populations.csv) · [Transfer across networks](../transfer/README.md)

**Five of 21 primary contrasts favored treatment.** Twelve missed and four remain unresolved. These counts refer to one fixed measure and time per study. They include a favorable cognitive test from a trial that missed a second primary endpoint.

## What matters for independence?

- **Galantamine** in [mild to moderate Alzheimer’s disease](https://pmc.ncbi.nlm.nih.gov/articles/PMC3937252/) gave a smaller decline over two years in the analysis carrying forward the last observation. MMSE declined by 1.41 versus 2.14 points. Disability Assessment for Dementia scores fell by 8.16 versus 10.81 points (P = 0.002). The differences were modest. The study stopped early and missing follow-up matters. Serious events occurred in 129/1,024 versus 123/1,021. Gastrointestinal tolerability matters. These are symptomatic outcomes. This comparison does not identify a mechanism of disease modification.
- **Memantine extended release** in [moderate to severe disease on a cholinesterase inhibitor](https://pubmed.ncbi.nlm.nih.gov/23733403/) improved the 24-week cognitive comparison by 2.6 points [1.0, 4.2] on the Severe Impairment Battery. The daily living comparison was uncertain, +0.7 [−0.3, 1.8]. Serious events were 28/341 versus 21/335. This does not establish a gain in independence.
- **Donanemab** in the combined early symptomatic [TRAILBLAZER-ALZ 2 population](https://jamanetwork.com/journals/jama/fullarticle/2807533) slowed decline at week 76. Scores on the integrated scale changed by −10.19 versus −13.11, an adjusted difference of +2.92 [1.51, 4.33]. Instrumental activity scores changed by −4.42 versus −6.13. Both groups declined. Brain imaging showed edema or effusions in 24.0% versus 2.1%, with 52 symptomatic cases on treatment. Applicability and risk need specialist evaluation. A general RNA ranking cannot make that decision.
- **Semorinemab** in [LAURIET](https://www.neurology.org/doi/10.1212/wnl.0000000000207663) favored one cognitive measure by 2.89 points at week 49. The coprimary daily function difference was −0.83 [−3.39, 1.72]. The trial did not demonstrate a corresponding functional benefit.

## One mechanistic observation to follow up

[Check the arm descriptions first](FIELDS.md). Outcome 8 of the rilapladib record conflicts with the other nine tables. Five probability fields need the published interpretation. Neither issue changes the selected outcome.

**Rilapladib** is a hypothesis for people with evidence of vascular involvement. In [124 people with possible mild Alzheimer’s disease and cerebrovascular changes on imaging](https://pmc.ncbi.nlm.nih.gov/articles/PMC5975052/), a 24-week change in executive function and working memory favored treatment by 0.167 [0.021, 0.313], nominal P = 0.026. The analysis included 48 active and 56 placebo participants. The cerebrospinal amyloid beta 42 endpoint missed (P = 0.133). There is no demonstrated daily function benefit here. Serious events occurred in 8/61 versus 5/62. Adverse events led to withdrawal in seven versus two participants. These numbers are small.

[Testing the mechanism](../vascular/README.md) gave little support for a local association of microglial PLA2G7 with endothelial RNA or earlier memory loss. The authors proposed an effect in the circulation. That possibility needs its own measurements.

Our [original direction](measures.csv) for this test was wrong. The [result entry](https://clinicaltrials.gov/study/NCT01428453?tab=results) explicitly says positive treatment differences favor the drug. We used that direction, confirmed by the publication, as required by [the coding check](SCORING.md). We retained the initial coding in [the full review](adjudicated.csv). Under that coding the linked ranking gets one resolved hit instead of two. No claim of a successful program follows from a nominally favorable test among multiple endpoints.

## What did the networks find?

The main ParticleGAN target list tied five choices at APP. None of those five had a resolved favorable contrast and one was unevaluable. The measured ranking selected the same five. A different tie order could change the count. The expected yield over ties was 0.71 known hits. Enrollment alone found two in five.

Among 13 small molecules, the generated residual ranking found only galantamine among its four choices. Using measured profiles found two. Of 135 generations including blanks, 117 reached the 1,024-token limit. The [linked ranking](../transfer/README.md) chose galantamine and rilapladib, plus one miss and one unknown. The same two drugs also appeared on the fingerprint list. CellGemma similarity recovered all three observed favorable comparisons among four choices even with the reference state. These results do not show that learning a disease profile improved selection.

## Four unresolved tests

The [edelinontrine result](https://clinicaltrials.gov/study/NCT00930059?tab=results) gives a one-sided test and a 90% interval. [Lornoxicam](https://clinicaltrials.gov/study/NCT01117948?tab=results) and [piromelatine](https://clinicaltrials.gov/study/NCT05267535?tab=results) give arm summaries without a matching comparison we could verify. In [ENVISION](https://clinicaltrials.gov/study/NCT05310071?tab=results), six active and eight placebo observations were reported at week 78. The [study synopsis](https://www.biogentriallink.com/content/dam/global-development/general/biogen-trial-link/educational/en-us/pdf/csr/NCT05310071-Synopsis.pdf) describes why the efficacy comparison could not be evaluated. None of these unknowns earns zero-effect status.

## What was fixed and what was added later?

The [target list](https://github.com/difflabai/alz-perturb-gan/blob/71abc2b/research/rounds/2026-12-12-placebo/picks.json) and [molecule list](https://github.com/difflabai/alz-perturb-gan/blob/71abc2b/research/rounds/2026-12-12-placebo-molecules/picks.json) were committed before we downloaded the results sections. This was a retrospective comparison on public data, with prior knowledge of some studies. No new treatment assignments took place. The trials were selected from records with posted results. That can favor reported work. Approval, market access and clinical phase do not count as evidence of efficacy.

The [extra outcomes](secondary.csv) were selected after opening the trial results to put the primary observations in context. The order of the arms in our summaries is active then placebo. The estimates and P fields in the secondary table retain the source convention, including one-sided tests, differing time periods and, in some cases, placebo minus active. Blank entries mean no matching analysis recorded here. Do not treat these descriptive comparisons as a new set of independent positive trials. See the source before interpreting a secondary endpoint.

[Review decisions](adjudicated.csv) · [All rankings](credits.csv) · [Performance](retrieval.csv) · [Gain bounds](comparisons.csv) · [Eligibility for a further test](checks.csv) · [Sensitivity to generation seed](seed_checks.csv) · [Replay](REPLAY.md)
