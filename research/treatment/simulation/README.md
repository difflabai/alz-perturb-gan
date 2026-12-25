# Alzheimer’s · Which existing medicines might preserve memory and independence?

Our machine learning models simulate gene activity in brain cells from people with and without Alzheimer’s.

**10 of 193 medicines** had two usable lab readings. Pazopanib ranked first at the higher concentration. Three of six runs moved closer there, and none did at the lower concentration.

[Explore every medicine in this test](https://difflabai.github.io/alz-perturb-gan/simulation.html#explore) · [Simulation code](levels.py) · [Reproduce the numbers](REPLAY.md)

## How the simulation works

We used drug responses measured in neural progenitor cells. We compared simulated brain cell populations from older people with Alzheimer’s with those from older people without it. The medicine data came from much less mature cells.

1. **Model the starting point.** ParticleGAN learned sets of gene activity patterns from human samples. Each model represents each group with 64 points. We ran both groups through six saved models, covering three training splits and two random seeds. These points describe patterns. They add no independent samples.
2. **Apply a measured direction.** We took the genes that rose or fell after exposing cells to a medicine for 24 hours. We moved every simulated starting point in that direction. A smaller average distance to the reference group counts as closer.
3. **Change one assumption.** The lab data give us a direction in cultured cells. We don’t know how much of it would transfer to human tissue. Our standard step is 10% of the gap between the two observed group averages. We also tried 5% and 20% at the same concentrations. The drugs and the measurements stayed fixed.

Pazopanib ranked first. Its higher reading reduced the simulated gap by only **0.0032%**. At the lower concentration the gap grew by **0.0549%**. The result changed sign even before checking whether neurons kept working.

| Simulated step | Higher level | Lower level | Both |
|:--|--:|--:|--:|
| Half | 1 | 2 | 0 |
| Planned | 1 | 0 | 0 |
| Double | 0 | 0 | 0 |

Each count is out of 10 medicines. A change in the model’s assumed step is separate from a change in drug concentration. A larger step can move the points too far or sideways, even when a smaller one brings them closer. **This is a model of gene patterns in brain cells. The comparison cannot show whether someone will remember more or stay independent.**

[Exact measurements and shifts](levels/paired.csv) · [Per-model calculations](levels/high/runs.csv.gz) · [Lower concentration](levels/low/runs.csv.gz)

## Checks

**ParticleGAN picked pazopanib, belinostat and idelalisib.** We [published the choices](https://github.com/difflabai/alz-perturb-gan/tree/14bf83741c4b1aa0987bc5c839228a8af7ed208e/research/treatment/simulation/levels/high) using the higher concentration before checking the lower reading. None of the original three picks passed the external RNA check. The simple average scored 1 of 3. Across all 10 medicines, 2 met that RNA rule.

We compared the drug responses with Seattle brain samples from 53 people, 21 with Alzheimer’s and 32 controls. We checked whether the same genes rose and fell in the drug response and the separate reference. Both levels had to score above 0.05 on a scale from −1 (opposite) to 1 (same direction). The two drug directions also had to agree with each other, with a score above zero. These comparisons used independent tissue samples. **We did not observe a patient responding to a medicine.**

Lamotrigine and decitabine met the RNA rule in the full panel. The simple average placed lamotrigine third and ParticleGAN placed it sixth. At the higher concentration its direction score in the separate Seattle group was **0.0503**, just over the 0.05 cutoff. Repeating the calculation with different samples of donors gave a 95% interval from −0.0093 to 0.0888. The growth check was incomplete. We cannot tell whether either drug would preserve memory.

**Did the simulated populations add anything?** No medicine moved closer at both levels in even one of the six models. A calculation using just the two group averages also found no medicine that moved closer at both levels. Reversing the drug direction gave zero too.

For this extra check we went back to the saved runs and counted how often the *same* model moved closer at both levels. The six models share training samples. These counts show sensitivity to training choices. They do not give six independent confirmations. We kept the original three picks unchanged.

[Results for every medicine](levels/consistency.csv) · [Comparison totals](levels/controls.csv) · [How we counted](consistency.py)

We used the highest lab concentration no greater than an estimate of free drug in blood and another at most half as high. This screen excludes 183 medicines without two qualifying measurements. The estimate cannot establish a safe dose, duration or active level in the tissue. Listings in US or Canadian product records can miss drugs used elsewhere.

[Rules fixed before scoring](LEVEL_PLAN.md) · [All lists and scores](levels/methods.csv) · [External checks and uncertainty](levels/external.csv) · [All 193 eligibility decisions](levels/high/inventory.csv)

## Shortlist

**Before the two-concentration test, we tried predicting drug responses from chemical structure.** We trained a new model on 509 other compounds. We held out all 136 listed medicines and their chemical families. We used each predicted response to change the simulated profiles. The tissue models used PsychAD cortical neurons from donors aged 80 and older, with both sexes weighted equally in each group.

We asked whether the chosen drugs lowered the ratio of phosphorylated tau to total tau in lab-grown human neurons while preserving ATP, an indicator of cell energy. Both readings had to meet both conditions. Two of the five original picks had a low ATP reading.

| First five picks | Predicted rank | Rank with measured RNA | Neuron checks |
|:--|--:|--:|:--|
| Chlorpheniramine | 1 | 99 | No |
| Carbinoxamine | 2 | 98 | No |
| Brompheniramine | 3 | 114 | No |
| Hydroxychloroquine | 4 | 53 | No |
| Imiquimod | 5 | 33 | No |

Our original list scored **0 of 5**. A simple average found **0 of 5**. Both rules had the same test budget and picked 4 of the same medicines. We then repeated the simulation using gene responses measured in other cells. That replaced all five picks. ParticleGAN found **0 of 5** with those inputs. The average found **0 of 5**.

The chemical model predicted RNA less accurately than assigning every medicine the same average response. A constant response cannot rank medicines, but it exposed a weakness in our model. Two unrelated lists this short can easily have no picks in common. These were retrospective checks using existing data.

[Original forecast](https://github.com/difflabai/alz-perturb-gan/tree/8356c58c0cf02d0aa24243d68cea7b40fade1f08/research/treatment/simulation/predicted) · [Measured-input replay](https://github.com/difflabai/alz-perturb-gan/tree/30c9a987247a51b2ff0ca125161d464b088366d0/research/treatment/simulation/measured) · [Prediction errors](comparison/response.csv) · [All 136 ranks and lab results](comparison/assay.csv)

## Misses

**The simulation missed three statins.** Atorvastatin ranked 70th, lovastatin 116th and simvastatin 121st. All three passed the lab checks at 5 µM. The highest of their estimated free blood peaks was only about 0.003 µM. That gap prevents us from assuming these results would transfer to the brain.

**Chlorpheniramine** was our first pick. Given its actual gene response in other cells, we ranked it 99th. It missed the neuron check. A complete change in the top five does not prove a reversal. With only three matches in the panel, two unrelated lists can easily miss them all.

Safety also matters. The product labels warn of [drowsiness with chlorpheniramine](https://www.dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=5e886cc6-837a-4a8d-812f-b1090bd6b1c4), [serious skin reactions with lamotrigine](https://www.dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=474fb321-575c-4b97-9dbe-080061652ee4) and [severe liver injury with pazopanib](https://www.dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=115eb5bb-1403-fb3d-e063-6394a90ad320). The model cannot weigh those risks against memory or independence.

[Full benchmark](comparison/methods.csv) · [Original test rules](PLAN.md) · [Scoring code](assays.py)

## Next test

None of the medicines met all the criteria we set for this simulation. The next question needs a measurement of cell function.

Keep the simple average as the comparison. Ask whether a prediction made before testing can identify medicines that preserve connections and activity in viable human neurons at credible brain exposure. A treatment claim still needs better memory or daily function with tolerable harms.

We reran **6 existing generators** for the first screen, trained on ParticleGAN 0.19.1. The new code selects Unified v17 on version 0.20.0 and recomputes every learned point. The [separate JEPA experiment](../seaad_jepa/BENCHMARK.md) trained 70 ParticleGAN models, 20 with JEPA. We stopped before simulating a CLEC5A change. This experiment used older cortical neuron models, separate from that microglia test.

[Run the calculations](REPLAY.md) · [Earlier patient comparison](https://difflabai.github.io/alz-perturb-gan/jepa.html) · [Compare all three projects](https://difflabai.github.io/copd-perturb-gan/findings.html)
