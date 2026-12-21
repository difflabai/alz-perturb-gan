# Goal for ALZ research

Find treatments that help people at risk of or living with Alzheimer’s disease preserve memory and everyday independence, with harms they can tolerate. Prevention and slowing further decline both count. **Reversing established damage is a stretch goal.** To study reversal, document the deficit before treatment and measure subsequent recovery against the untreated course.

Use this goal across ALZ projects, including datasets, models, drug discovery and laboratory collaborations. For each project, name the treatment decision its result could change, the evidence we have, and the observation that would lead us to advance or drop the idea. Record useful negative results.

The first program milestone is a blinded test of whether a shortlist identifies drugs that preserve human neuronal structure and function at exposures achievable in the brain at tolerated doses. Compare the model’s shortlist with a simple evidence-based ranking. Freeze predictions before reading outcomes, hold out entire interventions, and seek replication in independent donors. An unexpectedly strong baseline is useful for choosing experiments.

Report what was actually measured. Distinguish RNA shifts, biomarkers, survival, function in cells, and benefit in people. For a compound, record the relevant active exposure and evidence of harm alongside benefit. Treat “unknown” as an open measurement. Clinical benefit requires evidence on cognition or daily function in people.

Start with the [current evidence and open decisions](STATUS.md#treatment-research). The dated records under `analysis/` describe individual studies, including their historical objectives, budgets and stopping rules.

Use [RESEARCH.md](RESEARCH.md) for the cross-project treatment report. Follow the [shared research format](research/PROTOCOL.md) when adding candidates or comparing a new ranking rule.

## Treatment work

Start with [the current treatment decisions](research/treatment/README.md). Keep each iteration tied to a named intervention, a relevant exposure and the functional observation that would change the decision. Use the saved disease models and CellGemma where their endpoints apply. Compare with a measured baseline and report control failures alongside apparent hits. Keep clinical forecasting and literature review secondary to the actual treatment question.

Use `scripts/train_particlegan.py` for the [current training comparison](research/treatment/current_v17/RELEASE.md#run-the-current-training-comparison). It gives both groups equal space in each update and passes labels on every draw.

For new ParticleGAN inference, check the latest stable release (0.19.1 on 21 December 2026) and select the ALZ `unified_v17` formulation explicitly when using its checkpoints. Preserve the training version for historical reproduction. The [earlier PR index](research/treatment/previous.csv) preserves the experimental history. Start new independent reviews from `main`.
