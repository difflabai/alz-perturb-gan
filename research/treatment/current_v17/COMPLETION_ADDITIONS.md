# Test the recovered counts separately

22 December 2026. The [registry comparison](COMPLETION_PLAN.md) is already fixed. The [additional counts](completion/external.csv) came from public trial reports. We know these outcomes. This exploratory check tests a practical limit on borrowing information across summaries.

* Keep the registry test intact. Reuse full-training ParticleGAN fits at 3,000 steps with the same baselines and seeds. Give no credit for the same trial twice. Use only records labeled `exits` absent from the registry comparison. Use the published counts of people who left because of an adverse event and the two group sizes. Show both estimates for different strengths or populations separately.
* For a medicine already represented in the training panel use the one split with its whole parent held out. For a medicine absent from the panel, average the four full-training splits equally. Never average across diseases. Keep each group separate. Recovery of the sign or size in one or two cases cannot establish prediction skill.
* Add these observed counts in a separate table to see whether previously unresolved signals meet the same screen. Never promote an inferred value to a measured one.
* Keep all original flags for traceability. As an additional check, count the trials in which a new exit signal would have prompted review despite a blank earlier flag. Also show how often a lower bound of two extra exits was missed. This checks coverage of our internal rule. It cannot validate safety or determine why an individual stopped.
