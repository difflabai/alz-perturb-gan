# Would the genes left out of the screen change our decision?

20 December 2026. This is a retrospective check. We know the original [tissue results](../tissue_check/README.md) and the direction of the original comparisons. We have not yet compared the new profiles with the complete drug responses. The [new profiles](context/differences.csv.gz) are fixed. Their inputs contained no treatment measurements.

## One comparison comes first

Did bumetanide change neuronal RNA opposite to the difference measured in older people? Use the [six-hour test](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE182761), 10 µM against vehicle, three cultures in each group. Keep the untreated control separately. Also check the two [sildenafil series](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE254742) at all five levels against their own controls. The cells are not the older cortical donors used in training. No independent person-level confidence interval for wells. Report whether every leave-one-out estimate stays above zero and whether each separate sildenafil series agrees. Keep the earlier [exposure limits](../tissue_check/README.md).

## Keep the treatment and the prediction the same

Start from the identical [treatment data](../tissue_check/REPLAY.md) with the original sample names, quality rules, visit pairing, units and scaling. Verify the archived contrasts on the original genes. Compare three fixed predictions from the [context study](CONTEXT_PLAN.md). Use the group difference from **ParticleGAN 0.19.0**, Unified v21 with both groups on each update, averaging seeds and training folds. Compare the measured group difference and the same measured difference first reduced to eight coordinates and then reconstructed, exactly as for the generator. Use the saved contrasts **before** turning them into text for CellGemma. This isolates the coverage of the measurement and the disease representation. No new network is trained on the drug response.

Compute three views of each prediction on exactly the same samples.

* The genes in the original 978-gene panel.
* The additional genes alone.
* All shared genes together.

Intersect exact symbols with the study’s approved gene mapping and the prediction. Require at least 600 common panel genes and 5,000 additional genes. Keep undetected genes when in both inputs. Record the number and fraction with no variation in the treatment matrix. Repeat leaving them out. Compare the **same** predictions across these panels. Do not attribute a difference relative to a *previous* model or study to gene coverage.

A positive value indicates movement opposite the case or maturation difference. Use negative centered cosine over genes. Calculate the projection on the unit direction, dropping one observation at a time, and removing the gene with the largest absolute centered product. Compare the small panel to 1,000 uniform gene samples of the same size without replacement, seed 20122026. Report the percentile using half credit for ties. These describe sensitivity to the choice of genes. Genes are correlated and are not independent biological replicates.

## What could change

At these high levels even a consistent change in RNA would only justify checking an independent measurement closer to active brain exposure. To call a change stable in this small comparison we require positive results on all genes and on the additional genes alone, including after dropping any one well or the largest contributing gene, agreement against the second control and consistency under both count scalings. Do not select among drugs, profiles, panels or doses based on these results.

We will not change a drug’s clinical status or infer recovery from a direction in RNA. The panel comparison has no authority to override exposure, cell health or a more direct functional test. Preserve the other readings, both versions of the count scaling when recorded, failed comparisons and all controls. Use no cross-disease aggregate.

## A separate check with two levels in one study

Use the [earlier neural and glial screen](../neural/PLAN.md) from [GSE164788](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164788). This is a cell line. Count distinct drugs separately from same-drug, same-plate comparisons. Keep the original sample map, 30,000-count threshold, whole library denominator, log2 counts per million plus one, and the within-plate vehicle. Use the original full Ensembl IDs without their version suffixes and only unique matches to approved symbols from the locked HGNC dictionary. Verify original counts and exclude unmatched wells. Require three retained wells per amount and six vehicle wells per plate.

Take all drug labels with 1 and 10 µM measured on one plate. Compare the two levels on the old panel, additional genes and all common genes as above, for the same three profiles. Retain exact molecule identity, health and exposure limits separately. Report how often the two levels agree in sign and have positive average scores. Require a positive **minimum** across individual wells at both levels for repeat support. Estimate chance agreement and false support by repeatedly assigning the observed numbers of wells to two groups without replacement from the same plate’s vehicle wells, keeping the shared remainder as vehicle. Use 10,000 draws per combination, seed 20122026, at least three remaining vehicle wells. Mark unsupported precision rather than substitute a different sample count. As a diagnostic for shared reference noise, also score observed groups against disjoint halves of the sorted vehicle wells. Report shared hits on the eight previously ranked medicines, all labels, and every pair in the [original exposure table](../neural/exposure.csv), including the identity caveat for metformin and revised binding limit for pazopanib. No refitting or nominations.
