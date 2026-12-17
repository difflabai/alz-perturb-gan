# Can we predict which drugs will leave fewer cells in the images?

**Only when we already know quite a bit.** The combined model caught ten warnings in ten choices. Every one had data from an earlier growth screen. Among the 187 drugs without those data, both ParticleGAN runs and the combined model got zero in ten.

This is one shared test across three disease projects. We counted each of 310 medicines once. All 47 methods saw the same candidates. The measurements used A549 lung cancer cells, 48 hours and the two highest levels in the study, 10 and 3.33 µM. A warning could make a gene result less convincing. It cannot show that people would benefit or be harmed.

| Pick ten from 310 | Low counts at both levels | Still low under stricter checks | Of those, away from outer columns |
| --- | ---: | ---: | ---: |
| Earlier growth panel | 9 | 9 | 6 |
| Gene responses in two other cells | 9 | 7 | 4 |
| CellGemma with measured cells | 7 | 5 | 5 |
| CellGemma with generated cells | 7 | 5 | 5 |
| Combined model | 10 | 10 | 7 |
| Combined without generated cells | 10 | 10 | 7 |
| ParticleGAN runs | 9 and 10 | 8 and 9 | 5 and 7 |
| ParticleGAN changes to good examples | 9 and 9 | 7 and 8 | 6 and 6 |
| Unchanged examples | 9 and 9 | 7 and 8 | 6 and 6 |
| Random changes of the same size | 9 and 9 | 7 and 8 | 6 and 6 |

The combined model chose drugs from eight families. It found nine, nine, nine and ten warnings when trained on 25%, 50%, 75% and 100% of the available families. With and without generated cells it selected nine of the same ten drugs at full size. Its average precision across all 310 was 0.721 with generated cells and 0.725 without. The two ParticleGAN runs reached 0.599 and 0.743. The rankings did not meet the [two-run improvement rule](PLAN.md).

### Where we need help

| Earlier growth readings near the two levels | Medicines | Warnings | Stronger warnings |
| --- | ---: | ---: | ---: |
| Available for at least one level | 123 | 47 | 25 |
| Neither level | 187 | 10 | 0 |

A random list of ten would find about 1.84 warnings overall and 0.53 in the group without earlier data. There was no stronger warning to find among those 187. The weak results there cannot distinguish poor predictions from unreliable measurements. We cannot use these models to declare missing checks clear. The high hit count in the larger group also depends on which compounds had been screened before.

### Why did 24 proposals choose the same drugs?

We fed the generator different inputs and measured the variation in its 16 output weights. At update 1,200 all 64 stored particle centers were still distinct in both runs. The average spread of their generated weights had fallen to 0.0017 and 0.0024. Even on 64 fixed random inputs it was only 0.0002 and 0.0005. The outputs converged despite different inputs. We did not establish which training setting caused that.

On the development split used to narrow 24 proposals to four, each final run produced **one distinct top ten**. Keeping each good example and adding the generated change restored 24 lists in both runs. The original examples already produced 24. On the held drugs, the final adjusted and unchanged examples picked the same ten in both runs. Replacing generated inputs with measured ones at the original fixed ParticleGAN weights also kept every selection. Extra proposals did not improve our choices.

We retrained the two searches with [ParticleGAN 0.18.1](https://pypi.org/project/particlegan/0.18.1/) and ALZ Unified v17, seeds 22 and 251. We reused frozen [CellGemma](https://huggingface.co/google/cellgemma-e4b), assay network and chemistry features, and other-cell RNA profiles. Both searches replayed exactly here. The 63 additional medicines without archived model inputs remain in the image analysis only.

[Every choice and outcome](selected.csv) · [Methods](methods.csv) · [Learning curves](learning.csv) · [Paired differences](comparisons.csv) · [Search diversity](search.csv) · [Seed 22](spread_22.csv) · [Seed 251](spread_251.csv) · [Reproduction](REPLAY.md) · [Return to the drug results](README.md)
