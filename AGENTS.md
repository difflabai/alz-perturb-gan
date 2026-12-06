# Goal for ALZ research

Find treatments that help people at risk of or living with Alzheimer’s disease preserve memory and everyday independence, with harms they can tolerate. Prevention and slowing further decline both count. **Reversing established damage is a stretch goal.** To study reversal, document the deficit before treatment and measure subsequent recovery against the untreated course.

Use this goal across ALZ projects, including datasets, models, drug discovery and laboratory collaborations. For each project, name the treatment decision its result could change, the evidence we have, and the observation that would lead us to advance or drop the idea. Record useful negative results.

The first program milestone is a blinded test of whether a shortlist identifies drugs that preserve human neuronal structure and function at exposures achievable in the brain at tolerated doses. Compare the model’s shortlist with a simple evidence-based ranking. Freeze predictions before reading outcomes, hold out entire interventions, and seek replication in independent donors. An unexpectedly strong baseline is useful for choosing experiments.

Report what was actually measured. Distinguish RNA shifts, biomarkers, survival, function in cells, and benefit in people. For a compound, record the relevant active exposure and evidence of harm alongside benefit. Treat “unknown” as an open measurement. Clinical benefit requires evidence on cognition or daily function in people.

Start with the [current evidence and open decisions](STATUS.md#treatment-research). The dated records under `analysis/` describe individual studies, including their historical objectives, budgets and stopping rules.

Use [RESEARCH.md](RESEARCH.md) for the cross-project treatment report. Follow the [shared research format](research/PROTOCOL.md) when adding candidates or comparing a new ranking rule.

For new patient-outcome attempts, use `research/patient_outcomes/reproduce.py` and its [pinned ALZ Unified v17 configuration](research/patient_outcomes/formulation.json). The [clinical report](research/patient_outcomes/README.md) documents the fitting, scoring and replay paths.

Register new treatment fit groups in `research/fit_groups.txt` and run `python -B research/verify_formulation.py --check-pypi` to verify the current release, installed sources and saved fits against the ALZ formulation.
