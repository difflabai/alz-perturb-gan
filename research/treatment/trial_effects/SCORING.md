# Scoring details fixed before the registry results download

The [protocol](PROTOCOL.md) and first lists are already committed. The second panel, prompts and models are specified. These notes make the handling of ties, unknowns and duplicate targets explicit. Public trial outcomes and earlier analyses of some drugs are known.

## Frozen endpoints

Identify the analysis by study ID, primary ordinal in the protocol, matching outcome title, population, time and result group IDs. The results may include extra rows or repeat a title across visits. Treat a baseline-only record as baseline. Where the result entry covers several visits use the designated primary time, otherwise the last eligible blinded visit. A trial using a per-protocol sensitivity analysis requires its main population result first. Preserve the registry and primary source references and indicate the direction. A treatment-minus-placebo change above zero favors higher FEV1 and density. A rate or risk ratio below one favors fewer exacerbations or fractures. Check the coding for cognitive, functional and integrated outcomes individually. Show the source convention, including reversals.

Retain actual tests and estimates separately. Use the designated two-sided superiority P value when present. Show any disagreement with the matching 95% interval. An unresolved difference in conclusions on the same analysis requires review and remains unknown. A one-sided test or descriptive arm difference alone cannot establish superiority. A terminated or brief study without evaluable evidence on the fixed contrast remains unknown. A pass does not imply a clinically important change, a successful co-primary comparison, an acceptable harms profile or suitability for treatment.

## Comparison

Use the fixed number of slots, holding selected trial membership constant except when making the specified omissions. Rank ties by exact saved score. For the expected count assign every drug in a tied boundary block the remaining slots divided by block size. Report the lower and upper changes in favorable hits against each comparator separately. For each unresolved drug the contribution is either zero or the difference in its allocation weights. This links the same uncertainty across both methods. Also report the uniform expectation on the same panel with unresolved cases set first to zero then to one.

Average precision uses only resolved cases. At each distinct score multiply cumulative precision by the fraction of all positive cases added at that score. Report an undefined value if there is no positive. Do not exclude an unresolved choice from the list denominator. Simple controls on the full set are measured change, empirical reconstruction, reference abundance, target popularity, other indications and enrollment. In the molecule comparison include the measured-state Google score and compare to the parent methods as well. Only the fixed primary is eligible to pass.

Omit one shared gene at a time by removing every drug mapped to it, even in complexes. Keep the original scores on the rest, refill the same number of slots, and show every remaining comparison. Require a positive lower gain for the primary against the direct control on the remaining panel. In the molecular comparison also check the measured state. Report inability to test if the remaining panel is smaller than the budget. Repeat the full comparison among drugs with at least one unique gene measured. Report the individual seed rankings for the RNA comparison as sensitivity checks only. Never replace a primary with one of these alternatives.

The tests do not require new patient-level predictions. The lookup data are public study summaries. Do not mix unknown reporting, a negative comparison, harms, surrogates and measures of daily function.

## Eligibility and treatment exposure

The [study table](populations.csv) joins our [short eligibility review](groups.csv) and [specific measures and treatment arms](measures.csv) to the [registry snapshot](context_hashes.csv). We summarized these from the protocols before retrieving the new results. The table describes study entry criteria and assigned exposure. It does not measure adherence, active tissue concentration or the characteristics of every person analyzed. Empty fields mean no summary recorded. Dose entries summarize the active trial arms for identification only. The model input concentration has no dosing interpretation.

There are 17 cognitive or memory measures and four global or integrated measures. Ten registrations show termination. Keep all ten in the panel. For rilapladib the protocol text defines lower scores as better for the working memory and executive function composite. Check the exact sign and coding before interpreting the comparison, including the main publication if the sources differ.
