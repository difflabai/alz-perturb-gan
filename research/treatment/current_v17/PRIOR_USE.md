# Does giving medicines their own five places help?

**Our five picks gave no confirmed pass. Four were unclear.** All five changed the second tau reading, but none had a clear interference check. When we examined the three passes further down the list, all three had warning signs in human neurons.

![One of the five missed the optical control and four were unclear. The original score found one pass.](../../../docs/prior-use.svg)

## What did we find outside the first five?

The [tau fragment test](https://pubchem.ncbi.nlm.nih.gov/bioassay/1460) and [optical control](https://pubchem.ncbi.nlm.nih.gov/bioassay/1463) came from a linked experiment. They cannot tell us whether a drug preserves memory. Among all 20 compounds, 17 had a favorable second tau reading. Only three had a clear optical control. Twelve controls were inconclusive, including nine compounds that might dim the signal. Gallic acid failed. The other four in our five remain unresolved.

We linked each pass to a [separate human neuron screen](https://pmc.ncbi.nlm.nih.gov/articles/PMC6414424/) by its parent structure. We flagged an energy score below −1 at 5 µM. The [four readings](FIRST.md) are repeats in one donor line. A low reading raises a concern and cannot by itself establish cell loss.

| Later pass and rank | Tau half-response | Low energy readings | Survival in a different study at 2 µM |
|---|---:|---:|---:|
| **Nifedipine · 7** | 3.55 µM | 2 of 4 | 80% |
| **Daunorubicin · 11** | 4.47 µM | 4 of 4 | 33% |
| **Homidium · 13** | 3.98 µM | 4 of 4 | 98% |

The [survival values](SURVIVAL.md) are relative to control in another experiment. They do not establish a safe dose. None of the three passed that study’s combined amyloid and survival rule.

* **Nifedipine** had two low readings followed by two clear ones. The neuron test used about 15 times the [total blood peak reported for one product](RECHECK.md). The free concentration in brain tissue is unknown.
* **Daunorubicin** had low energy readings throughout. The [hydrochloride label](https://www.dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=ff6b9bd4-8a9f-400f-a0b9-70e25fa8a28f) describes cardiac toxicity. The ranked material was the parent. We have no matched safe exposure in the brain.
* **Homidium** was the only added lab pass. The screen recorded the [ethidium ion](https://pubchem.ncbi.nlm.nih.gov/compound/3624) in [one submission](https://pubchem.ncbi.nlm.nih.gov/substance/26752991). The neuron record names the bromide. [ChEMBL 37](prior_use/chembl.csv) records phase 2. We could not confirm a corresponding human product, a safe brain exposure or evidence of better function. The [veterinary use of its salts](https://pmc.ncbi.nlm.nih.gov/articles/PMC5142301/) and [mutagen warning for ethidium bromide](https://ehrs.upenn.edu/health-safety/lab-safety/chemical-hygiene-plan/fact-sheets/fact-sheet-ethidium-bromide) are reasons to scrutinize that match. We would set it aside.

**Availability check.** Only four had literal US or Canadian product listings in the snapshots. Nifedipine passed and three were unclear. All four would fit in five places. Our next useful evidence would show preserved neuron function at a credible free exposure, then a benefit in memory or everyday activities.

## Did ParticleGAN improve the choices?

The original lab score found nifedipine and had two unclear results. The difference against it was −1 confirmed pass, with a paired 95% interval from −3 to 0. Depending on how the unmatched unclear results resolve, the difference could range from −2 to +2. The starting rule and the final model picked the same five, so resolving these outcomes cannot separate those two lists.

Both seeds kept 14 passes in 20 training choices. A quarter, half and all of the training data each found zero confirmed passes in the reserved five. Four, three and four results respectively were unclear. Shuffling the training answers also gave zero confirmed passes with four unclear. Restricting the earlier search to these same compounds would have found no passes with three unclear. That earlier search could use other candidates’ families during training.

## How we checked

1. We [previously found](ATTAINABLE.md) that some promising lab results could never rank high enough. We set aside **20 compounds from 17 chemical families** before retraining. We kept 15 earlier matches and added 5 through [ChEMBL and DrugCentral](prior_use/candidates.csv). Eligible records can include experimental or withdrawn substances. A literal listing only covers the products and countries searched. [Correcting the structure import](PRIOR_IDENTITY.md) prevented ambiguous chemical matches.
2. We kept 25 other relatives out. On 927 training compounds from 465 families, we rebuilt [16 scores](COMPONENT_PLAN.md) with each training group held out in turn. We used [ParticleGAN 0.19.1](RELEASE.md) to propose combinations of those scores, beginning with 24 strong rules and repeating the search for four rounds. We compared **five choices per method** in one reserved list. The two model seeds give a stability check. They add no laboratory observations.
3. The study is retrospective. We already knew earlier results. We [saved the lists](https://github.com/difflabai/alz-perturb-gan/commit/7f439064714cbccea8ba90c0c4cea726c6f98213) before joining the reserved grades in this comparison. Our [rule](PRIOR_USE_PLAN.md) required two extra passes over every comparison, no loss of successful families and a gain robust to uncertainty and missing outcomes. We resampled whole chemical families 10,000 times, comparing each pair on the same draws. The intervals describe selection within this panel. They do not measure treatment effects.

[All ranks and results](prior_use/results.csv) · [Tests by step](prior_use/checks.csv) · [Other measurements](prior_use/context.csv) · [All 48 rules](prior_use/pairs.csv) · [Learning curves](prior_use/curves.csv) · [Reproduce](PRIOR_REPLAY.md)
