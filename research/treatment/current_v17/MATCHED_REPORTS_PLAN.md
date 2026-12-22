# How much can we recover from differently named serious reports?

22 December 2026 · [Earlier direct comparison](DIABETES_CHOICE.md) · [Shared rules](../../PROTOCOL.md)

**Retrospective sensitivity check.** We know earlier results, several large trial counts, the separate names used in the trial records, the original drug choices and the published TECOS fracture total. This is a check of previously selected medicines, not a fresh discovery screen. No event count is a diagnosis, incidence of a chronic disease, measure of daily function or basis for changing a treatment.

## Which people and choices?

Keep the [11 previously matched diabetes trials](diabetes_choice/arms.csv). Add the [15 comparisons in the bone project](https://github.com/difflabai/osteoporosis-perturb-gan/blob/main/research/treatment/current_v17/fall_risk/arms.csv) and the remaining direct tablet pairs from our [additional trial panel](additional/groups.csv). Deduplicate registrations by preferring those first two locked arm selections. The 30 active comparisons include one separate unmasked study, GRADE. Report the first 11 and the next 19 separately. The groups and follow-up periods vary. The comparisons test a prediction within each trial, with no common treatment effect assumed.

Keep the eight [existing scores](diabetes_choice/scores.csv). Add all five remaining distinct small molecules with comparable archived 1 µM prompts, including the two common sulfonylurea comparators. Rerun only changed questions using the same CellGemma snapshot on the ParticleGAN 0.19.1 Unified v17 profile. Verify every new call twice and reuse the blank. Check the older v21, measured and compressed inputs. Within each trial prefer the higher balanced score, use the same tolerance for ties and keep an always-first, always-second and equally likely choice as controls. Freeze the scores before joining the extra counts.

## What counts?

Use serious reports only. Require explicit numbers in both groups. Preserve each listed term, severity, trial, interval and assigned denominator. Treat a missing report as missing. Exclude repeated periods, pooled totals and subgroups that would double count a participant.

- COPD starts from “Chronic obstructive pulmonary disease”. Extend to explicit exacerbations including infection, exacerbated chronic obstructive airways disease, and admissions explicitly labeled as COPD exacerbations. Exclude generic bronchitis, emphysema, asthma overlap and unspecified obstruction.
- Bone starts from “Hip fracture”. Add femoral neck and explicitly trochanteric fractures. Keep an unspecified femur fracture, pelvic fractures and falls separate. All-fracture analyses and scan findings answer other questions.
- Alzheimer's starts from “Dementia Alzheimer's type”. Also check any explicitly named dementia (including vascular, mixed, Lewy body and frontotemporal) as a **different**, broader outcome. Keep cognitive disorder, amnesia, memory complaints and delirium separate. An effect on any dementia would require its own confirmation.
- Keep serious low blood sugar, falls, ketoacidosis, all serious events and deaths separate. Check whether people were actually followed for the event and whether a more specific patient measure exists.

With multiple reported terms in the same people use the largest count and the smaller of the sum or group size as lower and upper bounds. Combine bounds only across known disjoint arms. They cover the people behind the **reported codes**. An unlisted code could change the answer. Require consistent denominators. A direction survives overlap only if every possible risk in one arm is lower than every risk in the other. For the two extreme assignments calculate exact 95% conditional odds intervals. Treat a range spanning equality or an unreported result as unresolved. These are descriptive sampling checks. No adding reports as independent people.

Show trial and pair coverage before and after widening the definition, group counts, all unresolved comparisons, the fraction of overlap-stable directions each rule gets right and the result without each drug pair. Count repeated trials for one pair once in a separate check. Conflicting directions stay unresolved. Require more correct pair directions than all controls, leave-one-pair stability, at least two independent same-pair trials with intervals favoring the choice and relevant patient evidence before prioritizing a new comparison. No promotion from sparse reports.

## Separately compare three placebo trials

For the eight-drug question consider the trials that required type 2 diabetes and established cardiovascular disease and followed people for roughly three years. Use [TECOS](https://pubmed.ncbi.nlm.nih.gov/26052984/), [EMPA-REG OUTCOME](https://pubmed.ncbi.nlm.nih.gov/26378978/) and [VERTIS CV](https://pubmed.ncbi.nlm.nih.gov/32966714/). Compare the latter two individually with TECOS on the original exact term only. Use both active doses where assigned. These projects have already seen the counts. No extra search for a favorable subset. Require an exact term in both trials and condition on the trial margins and the combined active count to compare the two placebo-relative odds ratios. Report both within-trial results first, the six two-sided tests with a joint Holm adjustment, differences in populations, placebo risks and collection windows, and the effect of losing either study. No raw cross-trial rate comparison. Do not treat the two estimates that share TECOS as independent.

Treat this as a diagnostic for the model's preference. Different background treatments, reporting and competing events can change the relative odds. The [assumptions for indirect comparisons](https://training.cochrane.org/handbook/current/chapter-11) may fail here. The placebo comparison cannot settle a choice between active drugs. Preserve the direct comparison and its limitations.
