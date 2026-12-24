# Did a correctly paired teacher help?

**Yes, compared with the other neural encoders. PCA still did better.** On 37 held-out SEA-AD development donors, JEPA recognized the two halves of the same nucleus 84.13% of the time. PCA reached 87.68%. This tests retained cell information. The separate GAN experiment measures how well a generator predicts populations from other people.

![JEPA beats reconstruction and a shuffled teacher by 2.74 and 2.05 percentage points. It trails PCA by 3.55 points.](results/pairing.svg)

## A harder test than masking

When we hid 40% of a cell's expression entries, every method could pick its own clean vector over a random other cell from the same donor more than 99.99% of the time on average. The hidden and full views shared most measurements. We specified a [second test](PAIRING_PLAN.md) after seeing that near-ceiling behavior.

We randomly split each nucleus's recorded molecules into two disjoint groups. Given the first group, the encoder had to choose between two second groups. One came from the same nucleus and one from another nucleus from the same donor and subtype with a similar total count. The score is the fraction of times it chose the right partner using cosine similarity. A tie earns half credit.

Of 68,128 opportunities across four random splits of 17,032 nuclei, 67,696 could be paired. An unmatched nucleus was omitted from each odd-sized donor and subtype group. No half was empty. We averaged within donor, then over splits and model seeds, then equally across the 37 people.

| Method | Correct | JEPA minus method in percentage points, 95% interval | Donors where JEPA did better |
|---|---:|---:|---:|
| PCA | 87.68% | −3.55 (−3.91 to −3.20) | 0 of 37 |
| JEPA | 84.13% | Reference | — |
| Shuffled teacher | 82.08% | +2.05 (1.80 to 2.31) | 37 of 37 |
| Masked reconstruction | 81.39% | +2.74 (2.42 to 3.06) | 37 of 37 |

All three learned encoders saw the same samples and entry masks and had identical weights at the end of the 200-update warm-up. During the next 1,000 updates the shuffled control reassigned each target to a different cell in the same batch. Repeated draws of the same cell could never become their own negative controls. Across 15 controls this changed 3,840,000 assignments. An independent implementation without the shuffle exactly reproduced the student weights and whitening transformation at seed 0 in each fold.

JEPA cleared the prespecified one-point margin over both neural controls, with the lower bound above zero in each comparison. The intervals resample people within stage 20,000 times and keep the fits fixed. The 37 held-out scores use overlapping training sets. The halves of a count vector are complementary. They are neither repeated laboratory measurements nor independent donors. Technical differences can help identify a nucleus even when they say little about pathology.

## What else could explain the result?

After the registered test we asked how much the choice of scaling mattered. The primary comparison divides PCA coordinates by their training standard deviations and whitens the learned vectors with their training covariance. This can amplify small, noisy dimensions. We removed that step for **every** model using the same frozen weights and the same decisions to match cells. Rerunning the registered analysis returned identical tables.

| Encoder | Scaled as used by the critic | Centered only, exploratory |
|---|---:|---:|
| PCA | 87.68% | 91.26% |
| JEPA | 84.13% | 88.64% |
| Shuffled teacher | 82.08% | 87.55% |
| Masked reconstruction | 81.39% | 88.44% |

With the original coordinate scales, JEPA's advantage over reconstruction shrank to **0.20 percentage points**. PCA remained ahead of JEPA by 2.62 points. Neither scaling improves the case for replacing PCA on this task. The main GAN fits keep the original scaling and their own decision rule.

## Other diagnostics

* Median effective dimension before whitening was 20.0 for JEPA and 20.5 for masked reconstruction across all 20 fits per method. Effective dimension is the exponential of entropy of the normalized covariance eigenvalues. All 50 dimensions had positive variance. The maximum absolute difference between whitened training second moments and the identity matrix was below 0.000001.
* The separate classifier used to label generated cells agreed with measured labels on 71.98% of held-out cells. Averaging recall equally across the six subtypes gave 63.23%. The lowest recall was 46.09% for Micro-PVM_3-SEAAD. Interpret within-subtype results cautiously.
* The reconstruction-only model never optimizes the predictor head. Its raw prediction-distance trace is included for reproducibility. The comparison uses the representations passed to the critic, leaving that head out.
* With shared compute, median time for one 1,200-step CPU fit was 142 seconds for JEPA and 139 seconds for reconstruction. These are elapsed times on this host. They are unsuitable as performance promises for another machine.

[Matching results](results/pairing.json) · [Per-seed data](results/pairing.csv) · [Scaling sensitivity](results/unwhitened.json) · [Alternate scaling by seed](results/unwhitened.csv) · [Masks and training checks](results/masking.csv) · [Classification results](results/classifier.csv) · [Reproduction](REPLAY.md)
