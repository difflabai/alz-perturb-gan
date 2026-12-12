# Can a longer RNA prediction identify the known inhibitors?

**No consistent separation across profiles.** The 27 extended batches are the [planned sensitivity analysis](PROTOCOL.md) of the same molecules, seeds and profiles. All 270 generations start with the earlier text. At 8,192 tokens, 199 still hit the limit. An extended output can change the decoding of genes in the prefix because the decoder uses ranks and counts across the response.

## Human neurons

For the measured [A/A versus G/G RNA response](README.md), AR9281 again ranked first, its mean cosine rising from +0.0124 to +0.0297. Omitting it left chance separation between the three remaining reference inhibitors and four weak controls (6 of 12 comparisons). EC5026 fell from third to fifth. One of three EC5026 scores was negative. Both lengths gave 10/16 correctly ordered comparisons overall, matching the chemistry and tau/ATP controls. The longer responses won two matched pairs, AR9281 and TPPU. Seven of the 16 matched label assignments did at least as well. One person's cell line cannot resolve effects on memory or everyday function.

[Measured-profile cosines](extended/allele_matches.csv) · [Rankings](extended/allele_ranks.csv) · [Swaps](extended/allele_ordering.csv) · [Omissions](extended/allele_omit.csv)

## Known-class test in all three tissues

Each model entry gives matched wins out of four followed by the number of correct reference-versus-weak comparisons out of 16. These scores use the same references as the original 320-token test. The two columns on the right count correct same-molecule recovery from the other seeds and outputs reaching the token limit, respectively.

| Cells | Direct | Empirical | Conditional v17 | Separate v17 | Identity | Capped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Neurons | 2 · 9 | 2 · 9 | 2 · 9 | 2 · 8 | 65/72 | 34/90 |
| Basal airway | 0 · 2 | 2 · 5 | 1 · 4 | 1 · 4 | 80/96 | 119/120 |
| Osteoclasts | 3 · 12 | 3 · 14 | 3 · 11 | **4 · 15** | 26/48 | 46/60 |

The last bone comparison favors **TPPU** on average. Only two matched wins held in both osteoclast profiles. One of the four reference inhibitors, GSK2256294, had a negative score in both. Of 70 ways to assign four reference labels, two achieved an AUC at least this high. One in 16 matched swaps did. These are descriptive checks across many tests. Even a perfect classification of binding controls would require independent measurements of bone erosion, cell survival and bone formation.

EPHX2 appeared in no neuronal text, 41 airway texts and one osteoclast text. Twelve mentions came from blanks, and none came from EC5026. Mentioning a gene cannot establish enzyme inhibition. [Output coverage](extended/draw_stats.csv) · [Identity recovery](extended/retrieval.csv) · [Original references](extended/ordering.csv) · [Separate fits](extended/independent_ordering.csv) · [Ranks](extended/independent_ranks.csv)

## Putting the comparisons on the same genes

For the [secondary comparison](COMMON.md), we used all shared genes for each set of disease or maturation contrasts, including genes reconstructed outside each small fitted panel. Counts are 16,602 in neurons, 14,257 in airway and 17,517 in bone. With both lengths and all seed omissions, **no uncentered rule won all four matched pairs**. Subtracting the panel mean allowed four wins in some bone comparisons. Even there, at most three wins held in every profile. Reusing profiles, seeds or normalizations adds no donors.

- **Bone.** In the longer run, direct, empirical and separately fitted full contrasts each got 12/16 comparisons right. TPPU ranked first under all three at both lengths, but fell as low as third after dropping a seed. Its longer response opposed maturation in only one of two profiles. Conditional v17 placed it sixth at both lengths and placed a weak comparator first. A published [mouse study](https://doi.org/10.1016/j.jpet.2026.103835) reports reduced osteoclast formation with evidence at 10 µM, 100 times the nominal prompt, and lacks a direct resorption assay. Whether the RNA response carries over is a narrower question.
- **Airway.** GSK2256294 was first on the direct and separate short scores. The weak control CHEMBL217942 led both longer rankings. The direct reference missed every matched pair at the longer length. There is no evidence here for better breathing or activity.
- **Neurons.** The separate full reference put EC5026 first with 320 tokens and seventh with 8,192. In contrast, same-molecule matching across lengths, excluding the same seed, succeeded 68/72 times with a short query and 65/72 in reverse. On the same 15,217 genes, the allele response had slightly negative cosines with all three direct, empirical and separate control-minus-AD contrasts. The conditional reference changed sign across folds.

[All response projections](common_cosines.csv) · [Ranks](common_ranks.csv) · [Group scores](common_ordering.csv) · [Agreement](common_agreement.csv) · [Identity across lengths](common_identities.csv) · [Allele against disease](common_allele.csv)

## Replay

From the [same environment and input roots](README.md#replay), run the following in this directory. The first command checks model prompts, short configurations, saved outputs and decoding. To generate in a separate checkout, keep the short batches, move the extended directory outside the checkout and append `--generate --device cuda:1 --write` to the first command and `--write` to the other scoring commands.

```sh
python -B inference.py "$LUNG" "$BONE" --long
python -B ranking.py --long
python -B genotype.py "$DATA" --long
python -B independent_scores.py "$LUNG" "$BONE" "$DATA" --long
python -B common.py "$LUNG" "$BONE" "$DATA"
python -B -m unittest test_common test_allele test_mouse test_ranking test_window
```
