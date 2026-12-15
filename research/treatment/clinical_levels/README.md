# What is still missing for Alzheimer’s?

**Earlier report.** See the [comparison at the same drug levels](../common_levels/README.md).

**We found blood data for five more drugs. All five need lower gene tests.** We can still compare only 10 of 193 medicines. Those ten fell short. The other 183 remain open.

[Look up a medicine](https://difflabai.github.io/alz-perturb-gan/#medicines) · [Every result](current.csv) · [New comparisons](updates.csv) · [Study sources](sources.csv)

**Topotecan** shows why. Even counting all the drug in blood as available, the higher [study mean peak](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2007/020981s000_ClinPharmR.pdf#page=14) was about 0.10 µM. The lowest gene test used 0.8 µM. We can say the lab tested too high for this comparison. We cannot say what would happen at a lower level in brain cells.

## What would help most?

| Why we can’t judge a medicine | Count |
| --- | ---: |
| The lowest gene test was above every blood estimate | 152 |
| Only one reading was in range | 7 |
| No usable blood estimate | 24 |
| **Still open** | **183** |

Each medicine appears once. Open the [lookup](https://difflabai.github.io/alz-perturb-gan/#medicines) and choose a reason under **What’s missing?** The separate **Growth data for follow-up** filter finds 34 medicines where a new gene comparison could use growth measurements already on file. This describes which experiments could answer a question, without predicting which would succeed.

Look for lower readings in human neurons paired with a count of surviving cells, and check whether that exposure is plausible in the brain. The [independent neuron comparison](../extended/README.md) shows why a lower amyloid reading can mislead when cells are lost. Memory and daily function remain untested here.

## What changed?

We matched human blood records to 5 medicines. The [study table](sources.csv) lists the active ingredient, route, population or product, units and binding source. Four had two or more readings but none low enough. Phentermine had only one reading at 10 µM. Widening each range to half its low end and twice its high end left these conclusions unchanged. The frozen ParticleGAN 0.18.1 comparison gave the same answers. No model supplied a missing reading.

The remaining 24 medicines without a blood estimate also need additional gene measurements. A new blood reference alone cannot settle any of them.

## Reproduce the review

The [analysis plan](PLAN.md) and [pinned inputs](https://github.com/difflabai/alz-perturb-gan/commit/c826cc81b9b216ad38b231fbfdd4967a70d1ea98) come before the calculation. The underlying measurements were public and already inspected. This is a retrospective review. The estimates do not describe a treatment schedule or prove safety.

Run these checks from this folder with Python 3.11 and Pandoc for the last two commands.

```sh
python3 -B review.py --check
python3 -B test_review.py
python3 -B ../../build.py --check
python3 -B ../../test_charts.py
```

The optional `--chemistry` flag on `review.py` checks each full InChIKey and parent mass with RDKit. Add `--archive /path/to/growth.csv.gz` to check the exact extract from the [original growth data](../bounds/REPLAY.md). [Ranges](ranges.csv) lists each selected pair by source ID. Active rows are the published study intervals. Inactive rows widen them for sensitivity. [New growth checks](opportunities.csv) extend the [previous plans](../bounds/opportunities.csv) for newly fixed peaks only. A header alone means no additional fixed peak required a plan.

[Older report](../bounds/README.md) · [Other cell types](../paired_cells/README.md) · [Lower-level predictions](../levels/README.md)
