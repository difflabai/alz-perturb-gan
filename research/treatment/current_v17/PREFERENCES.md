# Did searching more combinations give us a better lead for daily independence?

**No. We would still look at galantamine first.** Both runs of the wider search kept galantamine third. A vote across proposals brought back resveratrol but lost galantamine. The smaller resveratrol trial needs confirmation. None of these rankings establishes that people stayed independent.

## Which result is useful?

**Galantamine** had a smaller loss of [daily skills over two years](DAD.md) and an uncertain result at 24 weeks in Japan. [Resveratrol](https://pmc.ncbi.nlm.nih.gov/articles/PMC4626244/) slowed the decline on one daily activity measure in a 119-person safety trial. It had about two extra people per 100 with a serious event in our [registry check](https://clinicaltrials.gov/study/NCT01504854?tab=results). This difference is uncertain. There is little basis here for a treatment choice on resveratrol.

**Eleven drugs had multiple studies among the 53 trials.** None of the 39 had two favorable results in this particular screen. In the wider search's retained list, about [three more people per 100](https://clinicaltrials.gov/study/NCT02956486?tab=results) on elenbecestat and [six more](https://clinicaltrials.gov/study/NCT04770220?tab=results) on valiltramiprosate left because of adverse events. [Scyllo-inositol](https://clinicaltrials.gov/study/NCT00568776?tab=results) had about eight more people per 100 with a serious event. These differences triggered our review. The comparisons do not establish the cause.

**Next decision.** Check what caregivers observed on the same daily skills scale after similar periods on galantamine. A better thinking score does not tell us if someone could dress, manage money or stay independent. [Nausea and early departures](https://pubmed.ncbi.nlm.nih.gov/39498781/) matter alongside average scores.

## Did ParticleGAN add anything?

**It explored more choices.** We asked ParticleGAN to mix the same 16 scores from drug targets and CellGemma. Each run produced 24 proposals. The [earlier settings](RANK_TRANSFER.md) gave one distinct shortlist per completed run at 1,200 updates. The wider search gave **17 and 21**. We used two runs of each configuration and let the training data choose a winner.

5 of 48 new proposals included two favorable results. Small random changes to the starting examples did this 3 times and random proposals did it 2 times. **We could only identify those particular lists by seeing the answers.** Neither run chose one. **Three of 48 proposals** found both signals with one warning. The warning was on resveratrol itself. Averaging all ranks put resveratrol third alongside semagacestat. The largest-trial rule kept galantamine with one warning elsewhere on its list. Earlier software checks put galantamine first and valproate third. The two searches are separate.

| How we chose 4 of 39 | Favorable | Unclear | With a warning |
|---|---:|---:|---:|
| Best starting rule | 1 | 0 | 3 |
| ParticleGAN with the option to keep that start | 1 | 0 | 3 |
| Best new proposal per run, combined | 1 | 0 | 3 |
| Average ranks across all proposals | 1 | 1 | 3 |
| Vote across all proposals | 1 | 2 | 3 |
| Average ranks across the best six per run | 0 | 3 | 1 |
| Average ranks across the 24 starting examples | 1 | 1 | 2 |
| Largest trials | 1 | 0 | 1 |

One vote per drug from its largest eligible trial. 2 drugs met our [statistical test](RANK_TRANSFER_EVIDENCE.md) and 12 were unresolved. Warnings can overlap favorable results. They flag an imbalance in reported harms or departures for us to check. A missing report cannot clear a drug. We designed the voting tests after seeing the first results. All these methods reuse the same studies.

When we gave more credit for larger differences, the starting list still included galantamine. The search displaced it with piromelatine. **All four final picks had a warning.** Using only the largest trial per training drug or removing generated tissue restored galantamine in this version. Removing generated tissue from the original training rule lost it. These decisions depend on the inputs.

[How to check our work](PREFERENCE_METHODS.md) · [Drug by drug](preferences/parents.csv) · [Every trial](rank_transfer/trials.csv) · [Individual rules](preferences/scores.csv) · [Votes and averages](preferences/group_scores.csv) · [Treatment report](../../../RESEARCH.md)
