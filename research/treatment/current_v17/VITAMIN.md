# Which add-on would we study for keeping everyday skills?

**We picked vitamin E. It was the only option that passed our comparison with placebo.** In one trial of people with mild to moderate Alzheimer’s already taking a memory medicine, those assigned vitamin E lost an average of 13.81 points on a 78-point daily activity scale. Those assigned placebo lost 16.96. The 3.15-point difference suggests slower loss. Nobody can tell from that group average how long an individual could keep dressing or cooking independently.

**The direct comparison with memantine was inconclusive.** The study also found no clear delay in needing more help. A simpler model picked vitamin E too. Changing how we represented it reversed our choice. We would prioritize independent replication with a measure of care needs and careful safety tracking. [NICE advises against vitamin E supplements to treat dementia](https://www.nice.org.uk/guidance/ng97/chapter/Recommendations). High supplemental amounts can [increase bleeding risk](https://ods.od.nih.gov/factsheets/VitaminE-HealthProfessional/), particularly with medicines that reduce clotting. This is a research lead only.

![On the daily activity scale, vitamin E preserved 3.15 points versus placebo, memantine 1.98 and the combination 1.76. Only the vitamin E interval excluded zero. All groups declined.](../../../docs/vitamin.svg)

## Did the model earn its pick?

We gave each method **one choice between two add-ons**. Google’s CellGemma predicted a gene response for each chemical form. We compared those responses with an Alzheimer’s tissue pattern learned with [ParticleGAN 0.19.1](RELEASE.md). A closer match to the opposite of the disease pattern earned a higher rank. The model never predicted activity points. The trial was public and known to us when we [set the rules](VITAMIN_PLAN.md). A random pick had a one-in-two chance of matching the only qualifying treatment.

| What went into the ranking | Choice | Vitamin E forms that ranked above memantine |
| --- | --- | ---: |
| **ParticleGAN and CellGemma, main test** | **Vitamin E** | **8 of 8** |
| CellGemma with measured tissue | Vitamin E | 5 of 8 |
| CellGemma with compressed tissue | Vitamin E | 8 of 8 |
| Existing use in moderate disease | Memantine | No model |
| ParticleGAN with the first gene only | Memantine | 0 of 8 |
| ParticleGAN after subtracting the reference tissue response | Memantine | 4 of 8 |

Changing one feature at a time exposed the limits of the result. All simple tissue inputs made the same main pick. Replacing the first predicted gene with our [two-position score](SECOND_GENE_PLAN.md) changed the decision. Both halves of the numerical calculation picked vitamin E independently. They check the same calculation and add no new evidence from people.

## The form of vitamin E mattered

The [trial capsules](https://pmc.ncbi.nlm.nih.gov/articles/PMC4109898/) contained synthetic DL-alpha-tocopheryl acetate. The body [removes the acetate](https://pubchem.ncbi.nlm.nih.gov/compound/86472). The released alpha-tocopherol comes in [eight spatial forms](https://onlinelibrary.wiley.com/doi/full/10.2903/j.efsa.2024.8953). We scored each form against memantine, then averaged the eight scores. The main comparison used the released molecule and each drug’s name.

| Input to ParticleGAN and CellGemma | With names | With names replaced by “compound” |
| --- | ---: | ---: |
| Released vitamin E and memantine, both 1 µM | 8 of 8 | 6 of 8 |
| Released vitamin E at 29 nM and memantine at 350 nM | 8 of 8 | 8 of 8 |
| Intact acetate and memantine, both 1 µM | **0 of 8** | **7 of 8** |

Each count shows how many vitamin E structures scored above memantine. The four 2R forms and the RRR form alone also won the main test. Without drug names both of those restricted comparisons went to memantine at 1 µM. The body [handles the forms differently](https://www.sciencedirect.com/science/article/pii/S0891584924000248). An equal average tests stability. It does not give the concentration reaching a brain cell or predict a mixture effect.

The lower concentrations come from different studies. One reported [29.2 nM in control spinal fluid](https://pubmed.ncbi.nlm.nih.gov/1984352/). We calculated a median of [62.71 ng/mL for memantine](https://pmc.ncbi.nlm.nih.gov/articles/PMC6722429/) in 21 treated participants, about 350 nM. We retained a zero and excluded participant 10 for documented nonadherence. Neither estimate measures the exposure added by treatment in this trial. In TEAM-AD, 435 people gave paired blood samples. An increase in alpha-tocopherol of at least 30% was seen in 82% on vitamin E alone and 74% on both treatments. Caregivers reported participants took vitamin E on about 65% of days in the vitamin E group.

[Exact structures](vitamin/panel.csv) · [Every form](vitamin/forms.csv) · [All comparisons](vitamin/sensitivity.csv) · [Hits and shared picks](vitamin/grade.csv)

## What happened to people?

[TEAM-AD](https://pubmed.ncbi.nlm.nih.gov/24381967/) randomized **613 people** taking an acetylcholinesterase inhibitor. Of these, 594 were men. Average follow-up was 2.27 years. The study tested 2,000 IU a day of vitamin E, 20 mg a day of memantine, both or placebo. Those amounts describe the study. They are not recommendations. We counted a treatment if the estimated difference in daily skills was at least two points, the 95% interval excluded zero in its favor and the reported P value after adjustment for six comparisons was below .05. Two points is our research threshold.

| Comparison | Daily skills, points | 95% interval | Adjusted P |
| --- | ---: | ---: | ---: |
| Vitamin E vs placebo | +3.15 | +0.92 to +5.39 | .03 |
| Memantine vs placebo | +1.98 | −0.24 to +4.20 | .40 |
| Both vs placebo | +1.76 | −0.48 to +4.00 | .49 |
| **Vitamin E vs memantine** | **+1.18** | **−1.04 to +3.39** | **.60** |
| Both vs vitamin E | −1.39 | −3.63 to +0.85 | .60 |
| Both vs memantine | −0.22 | −2.44 to +2.01 | .85 |

These are the [registered comparisons](https://clinicaltrials.gov/study/NCT00235716?tab=results). Positive values favor the first option. The study estimated effects over follow-up. The difference in the [last visit alone](vitamin/visits.csv) was only one point for vitamin E versus placebo. We checked the change scores and all three placebo contrasts against [Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC4109898/#T2). The printed placebo follow-up mean of 50 lies outside its interval of 38.82 to 43.17. We used the directly reported contrasts. Small rounding differences remain between contrasts and subtracted changes.

* **Independence.** Time to needing a higher level of help showed no clear difference across groups (overall P = .69). The increase in daily caregiver time was 2.17 hours smaller with vitamin E than with memantine (95% interval 0.63 to 3.71, adjusted P = .03). Against placebo the estimate was 1.79 hours smaller, adjusted P = .12. This second result did not clear the adjusted test.
* **Thinking.** Compared with placebo, vitamin E had a 1.80-point advantage on ADAS-Cog (adjusted P = .10) and 0.19 on MMSE (adjusted P = .84). Neither result established a cognitive benefit.
* **Combination.** Adding the two single estimates gives 5.13 points. The observed 1.76 was 3.37 points below that sum. The trial reported a negative interaction (P = .03). This cannot establish a mechanism or show the combination causes harm. It is a reason to test combinations directly.

| Arm | Assigned | In daily activity analysis | Completed study | People with a serious event | Deaths |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vitamin E | 152 | 140 | 90 | 82 | 26 |
| Memantine | 155 | 142 | 88 | 84 | 39 |
| Both | 154 | 139 | 89 | 83 | 32 |
| Placebo | 152 | 140 | 90 | 95 | 31 |

Only 357 completed the study. The primary model used available observations from 561. [Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC4109898/#T3) recorded 7, 10, 7 and 10 serious bleeding events respectively and 29, 31, 44 and 13 serious infection events. People can have multiple events. These counts do not establish cause or rule out treatment harms.

[All people and event counts](vitamin/participants.csv) · [All outcome contrasts](vitamin/effects.csv) · [Source verification](vitamin/trial.json)

## Has the result been repeated?

We found related evidence, with no matching independent confirmation. An [earlier trial](https://www.nejm.org/doi/full/10.1056/NEJM199704243361704) in more advanced disease found a delay on a combined measure after adjustment for baseline thinking scores. The unadjusted comparison was inconclusive. A [Cochrane review](https://www.cochrane.org/evidence/CD002854_use-vitamin-e-treatment-mild-cognitive-impairment-and-alzheimers-disease-ad) traced the daily activity result to a single trial and found no evidence of prevention in people with mild cognitive impairment.

The most useful next test would track daily activity, time to needing help and bleeding in a separate population with better representation of women. Record treatment already in use, formulation, adherence, blood levels and losses to follow-up. Keep memantine use separate because of the interaction. Count a result as recovery only if an established deficit improves relative to the untreated course.

## Reproduce the comparison

[Design and identities](https://github.com/difflabai/alz-perturb-gan/commit/5453d25766b9edde8cb940e0b02fc506978f4a2c) · [Decision code](https://github.com/difflabai/alz-perturb-gan/commit/d4b35a495a79790ee343a1e611c9fd6d407018b8) · [Frozen choices](https://github.com/difflabai/alz-perturb-gan/commit/37b37fe52e0d119835edc740903c63b362c8baa6) · [Trial and checks](https://github.com/difflabai/alz-perturb-gan/commit/c3cade68915d8136acea91d1862b8d24e791334f)

Use the [current environment](RELEASE.md) from this directory. We ran 212 distinct CellGemma prompts twice with the saved tissue profiles. Each of the 52 chemical inputs and the blank was evaluated in four contexts. The original named memantine and blank predictions reproduced exactly. Verify the committed outputs with

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for stage in panel infer rank trial eval
do
    python -B "vitamin_$stage.py" --check || exit 1
done
python -B -m unittest test_vitamin
```

For a source replay, save the three [public records](vitamin/trial.json) under the filenames listed there in `DATA`. The script checks their hashes. For inference use the pinned local [CellGemma](https://huggingface.co/google/cellgemma-e4b) snapshot in `GEMMA` and the 0.19.1 wheel in `W`.

```bash
python -B vitamin_trial.py "$DATA" --check
python -B vitamin_panel.py --model "$GEMMA" --check
python -B vitamin_infer.py "$GEMMA" --wheel "$W" --check
```
