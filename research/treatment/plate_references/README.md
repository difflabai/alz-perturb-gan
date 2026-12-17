# Can we compare Alzheimer’s drugs tested separately?

**Separate tests got the order right only half the time.** We checked 167 medicines at the high level. The shortcut gave us no reliable way to fill missing comparisons.

![Separate readings got 50% right at the high level, 52% at lower levels and 50% within blood estimates and growth checks. Chance averages 50%.](../../../docs/plate-references.svg)

Keep the direct nerve cell tests. Gene activity in immature cells can’t tell us whether a drug helps people preserve memory or everyday independence.

## How do we know?

We hid a test where two drugs were measured together on a lab plate. Using a separate plate for each medicine, we guessed which drug moved gene activity further in the desired direction in immature nerve cells. Then we checked the hidden result. Even the higher score can miss both treatment requirements.

| Separate readings | Drugs | Distinct pairs | Hidden plates | Correct | 95% range |
|---|---:|---:|---:|---:|---:|
| High level | 167 | 3,422 | 32 | 50.1% | 43–58% |
| Lower levels | 19 | 57 | 7 | 52.0% | 43–62% |
| Within blood estimates | 14 | 23 | 6 | 42.4% | 19–69% |
| Blood and growth checks | 8 | 12 | 3 | 49.8% | 24–78% |

Each drug gets the same weight. Ranges show how the result varies when we give different amounts of weight to whole chemical families. The high level was 10 µM. A pair can appear at several levels and in several rows. The last two rows require that both lab concentrations fit our estimates of the available drug in blood. The last row also requires [growth of at least 80%](../individual_wells/tables.py) in nearby tests. The groups differ, so a lower percentage cannot tell us what changing the dose alone would do.

**How many gaps could this cover?** Only eight medicines fit both our blood estimates and growth checks in this test. We found no extra pairs at those levels with separate readings, adequate growth and a link through common drugs. We left these pairs unscored. Even a correct order can’t supply a missing concentration, prove safety or tell us whether either treatment works.

## Did the extra information help?

Both ParticleGAN runs got about 50% right at the high level. Adjusting the readings using other medicines on the plates did about the same. A model using other kinds of cells reached 56%, with too much uncertainty to rely on.

| Method | High | Lower | In range | Also growth |
|---|---:|---:|---:|---:|
| Separate readings | 50.1% | 52.0% | 42.4% | 49.8% |
| Adjust for drug-free samples | 48.3% | 49.5% | 42.4% | 49.8% |
| Adjust for common drugs | 50.5% | 51.4% | 33.1% | 51.6% |
| Both adjustments | 49.9% | 52.0% | 33.1% | 51.6% |
| Regression with all signals | 48.9% | 48.5% | 46.0% | 61.8% |
| Regression without generated patterns | 50.3% | 47.8% | 37.7% | 53.5% |
| CellGemma with measured pattern | 48.3% | 54.9% | 47.0% | 42.8% |
| CellGemma with generated pattern | 48.2% | 54.5% | 47.0% | 42.8% |
| Other cell types | 55.7% | 51.4% | 57.6% | 64.6% |
| ParticleGAN 1 | 50.1% | 48.8% | 35.4% | 49.5% |
| ParticleGAN 2 | 50.4% | 49.8% | 33.1% | 51.6% |

A drug that appears on both plates can reveal how far one plate tends to read above the other. We tried this with many common drugs at once. We also trained ParticleGAN to combine those corrections with other data, including CellGemma predictions. Neither run consistently beat simply comparing the two readings or correcting them using drug-free samples.

The lower group had only 19 drugs and seven target plates. Only three plates contributed after both blood and growth checks. No lower-level pair had just one shared plate. We cannot use these results to vouch for comparisons of drugs that were never tested together.

[See the 12 main methods](comparison.csv) · [All 46 methods and checks](agreement.csv) · [Uncertainty](ranges.csv) · [Coverage](reach.csv) · [Plan](PLAN.md) · [Reproduce](REPLAY.md)
