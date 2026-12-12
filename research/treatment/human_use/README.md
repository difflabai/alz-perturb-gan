# A cognitive score is only part of the treatment decision

**Keep the daily-life question open for sodium oligomannate. Do not prioritize cilostazol for unselected mild cognitive impairment or huperzine A on the strength of the secondary higher-dose analysis.** Different populations and scales preclude ranking the drugs by points. The exposures below describe trials.

## What improved?

| Study and comparison | Cognitive result | Daily function or progression | Harm to keep in view |
|---|---|---|---|
| [GV-971 in China](https://pmc.ncbi.nlm.nih.gov/articles/PMC7967962/), 818 randomized with mild to moderate Alzheimer’s dementia, 450 mg twice daily for 36 weeks vs placebo | Adjusted ADAS-Cog12 change of −1.89 vs +0.26, difference −2.15 (95% CI −3.07 to −1.23). Lower scores favor treatment. | Daily function declined in both groups. ADCS-ADL difference +0.26 (−0.64 to +1.16), P = 0.57. Global CIBIC+ P = 0.059. | At least one serious adverse event in 8.1% vs 7.1%. Two deaths in the active group judged unrelated by investigators. |
| [COMCID in Japan](https://pmc.ncbi.nlm.nih.gov/articles/PMC10696485/), 159 participants with mild cognitive impairment who received study treatment, cilostazol 50 mg twice daily vs placebo up to 96 weeks | MMSE change −1.8 vs −1.3, no clear benefit. | Dementia in 20/78 vs 20/81, HR 1.12 (0.60–2.09). The population did not require proof of amyloid pathology. | Three vs two adverse-effect withdrawals. One subdural hematoma on cilostazol was considered possibly related. |
| [Huperzine A in the US](https://pmc.ncbi.nlm.nih.gov/articles/PMC3269774/), 210 randomized with mild to moderate Alzheimer’s, oral 200 µg twice daily vs placebo, also a 400 µg twice daily arm | Primary week-16 ADAS-Cog difference for 200 µg was about 0.02 points, P = 0.98. Higher dose favored treatment at week 11 but missed at week 16, P = 0.07. | No clear difference on daily activities or global assessment at either dose. | Serious adverse events in 9/69 at 200 µg, 11/68 at 400 µg and 6/73 on placebo. The estimates are imprecise. |

For GV-971, the table reports adjusted changes. Subtracting unadjusted means gives −2.54. The paper’s results text gives the negative sign for the lower confidence limit. Use that text when reading Table 2. The [international study record](https://clinicaltrials.gov/study/NCT04520412) reported suspension during COVID-19 and was last updated in November 2022 in the [retrieved record](international.json). A stale record cannot establish current recruitment or confirm efficacy. A convincing replication would measure independent everyday functioning and cognition together over longer follow-up, account for missing visits and document harms. There is no evidence here of structural recovery.

## Where the models have a say

The proposed routes differ. Enhancing cholinergic transmission could improve symptoms. A vascular intervention could affect perfusion or clearance. GV-971 has a proposed gut-mediated effect. A drug acting outside the brain need not leave an obvious signal in cortical neurons. [ParticleGAN 0.18.0 and the measured means](targets.csv) both give small positive case contrasts for PDE3A and ACHE in these neurons. That observation cannot establish whether inhibition would help.

[Cilostazol](coverage.csv) has an exact measurement in the neural progenitor **training** panel. It cannot count as independent validation. Huperzine A lacks that exact measurement. GV-971 is a [mixture of oligosaccharides](https://pmc.ncbi.nlm.nih.gov/articles/PMC6796854/) and has no single structure in this catalogue. We did not assign it a representative SMILES. Nominal in vitro concentrations provide no evidence of clinically reached active exposure.

For greater support on daily functioning, compare the [galantamine and donanemab trials](../trial_effects/README.md) in their specific populations and with their individual safety tradeoffs. A separate [blood-pressure program](https://pubmed.ncbi.nlm.nih.gov/40258956/) in uncontrolled hypertension addressed prevention of all-cause dementia. It cannot support reversal of established Alzheimer’s.

[Question](SCOPE.md) · [Reported measurements and links](measurements.csv) · [Within-trial arithmetic](contrasts.csv) · [Target and coverage code in the COPD PR](https://github.com/difflabai/copd-perturb-gan/tree/research/treatment-focus/research/treatment/human_use)
