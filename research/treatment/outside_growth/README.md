# Which Alzheimer’s disease experiments have the clearest data?

**Timing correction, 17 December.** The second lab used several cell health tests with different reading times. [Checking the source records](../cell_readouts/TIMES.md) shows which conclusions still hold. The original archive labels overstated how closely these tests matched.

**9 of the 25 proposed experiments have well documented checks from two labs.** Two CellGemma lists picked domperidone and nilutamide. Both now have two levels we can check across labs. We still need the gene results in developing nerve cells. No medicine earned a treatment recommendation.

![9 medicines still need two gene readings each. We changed the levels for two proposals.](../../../docs/paired-checks.svg)

[Find these medicines](https://difflabai.github.io/alz-perturb-gan/#paired-list) · [All local plans](next.csv) · [All three searches](three_studies.csv) · [How to reproduce this](REPLAY.md)

## What changed?

We started with a lab that measured growth. We found another that checked cell health in several ways. A fall can be a warning about the cells. A steady signal cannot tell us that a drug works or is safe. We looked for two levels that the second lab had tested in the same cells with the same method.

| What we can check | Experiments |
|---|---:|
| Original plans with nearby readings in the second lab at both levels | 11 |
| Same tests and cell lines at both levels | 10 |
| Still works across the blood estimates we checked | 9 |
| If we can also change the two proposed levels | 11 |
| With exact drug identities, sample quality checks and original well records | **9** |

The last two rows allow us to choose compatible levels again. We used the experimental records to pick the levels before looking for a favorable signal. These are exploratory designs. We already knew the overall results. Each still needs **two gene measurements** in the original cell type, before repeats. The cells in the second lab are different from the cells used to study Alzheimer’s disease. No test here measured memory or daily activity.

**The best documented plans are for albendazole, aripiprazole, cimetidine, domperidone, lidocaine, nilutamide, quinidine, riluzole and temozolomide.** We changed the levels for domperidone and cimetidine. For cimetidine the best documented comparison uses a different growth study. Imatinib and papaverine have a second check with less documentation.

The proposed levels for imiquimod, nilotinib and risperidone exceed some of the other estimates. Nilotinib has a lower growth pair we could use, but it lacks the paired second check. The other two would need new readings or a narrower study question.

## What could mislead us?

**Two cell tests disagree about tretinoin.** A growth screen gave 96–100% of its control signal. Another test found only 76% and 79% of the reference count for immature neurons near those levels. The latter used one drug sample and three wells per level. The reference includes low concentrations. The archive has no analytical pass for this sample. This is a caution about the experiment. It cannot establish harm in people. [Test description](https://clowder.edap-cluster.com/files/66df2dc2e4b0a7c65d2edf68/blob#page=1) · [Observations](tissue.csv)

The neural panel covered a pair within the earlier estimate for 11 medicines. Counts raised a caution for caffeine, dexamethasone and tretinoin. For azacitidine at 3 µM, one cell test gave 64% of its reference signal and a different one gave 98%. These are separate observations.

We could check 3 of 10 earlier comparisons with the same tests at both levels. One lacked the original growth data but already missed the gene target. A new cell check cannot change that. We also checked the 3 comparisons where the old analysis used one growth reading for both levels. None of the three has a second pair with enough of the same cell lines. The lab results are still incomplete for most of this search.

[All 193 medicines](coverage.csv) · [Same tests](same_tests.csv.gz) · [Each cell line](next_lines.csv) · [Every alternative](menu.csv.gz) · [Model comparison and common results](RESULTS.md)

## Did the models help?

Across the three searches we tested predictions on 659 measurements for 99 medicines. Only one crossed the new lab’s main warning threshold. ParticleGAN’s first ten missed it. None of the 324 measurements within the earlier blood estimate crossed the threshold. **Too few warnings to pick a model.** Neither ParticleGAN nor CellGemma can supply the missing gene measurements.
