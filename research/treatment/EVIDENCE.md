# Full evidence and replay

[Current treatment decisions](README.md) · [Earlier research PRs](previous.csv)

**Seek independent replication of the EC5026 learning curve.** In a [reanalysis of published mouse data](ephx2/MOUSE.md), time to escape fell 4.24 seconds per day faster with treatment. This was exploratory. The four planned behavioral tests were individually inconclusive after correction. Brain target engagement in people is unknown. [Figure and note for a replication group](ephx2/share.md) The [270 longer CellGemma outputs](ephx2/EXTENDED.md) again gave 10 of 16 correct reference-versus-weak orderings on measured neuronal RNA, tied with chemistry.

**Measure daily function as well as cognition.** During [open-label rivastigmine patch treatment](rivastigmine/README.md), 82 of 198 people maintained both scores, 81 maintained one and 35 maintained neither. Another 102 enrollees were absent from the file. The full baseline model missed 30 of the 116 people with worsening on either score. [Confirm three table labels with the authors](rivastigmine/clarification.md) before pooling results.

**Keep AZD1981 as a question for a neuron lab.** It passed the joint count rule in three rat culture repeats. In [human cell and mouse comparisons](glia/azd1981/README.md), results depended on the challenge and brain exposure remains unknown. [Ask about function, unchallenged cells and exposure](glia/azd1981/share.md) before treating this as a lead. A human drug interaction also limits interpretation.

**Check [the p38 results](glia/p38/share.md) before investing in more prediction.** Losmapimod moved three treated cultures toward control on one score. The direct reference beat both trained models. Whole-profile distance changed direction with normalization. For neflamapimod, repeated IL-8 measurements from seven people merit confirmation as a biomarker finding only. [Evidence and exposure limits](glia/p38/README.md).

**Check the [CNR1 assay comparison](plasma/secondary/share.md) before reusing those labels.** Seven strong results among 120 paired compounds all fell below the activity threshold in a second binding assay. Five had both functional measurements and none was active there. The [protocol differences and concentration limits](plasma/secondary/README.md) matter when interpreting this discrepancy. A [cross-project exposure audit](plasma/README.md) identifies additional reasons a culture concentration may not be relevant in people.

**Check [PRI-002 learning and recall separately](pri002/README.md).** The small early trial showed larger gains in word learning on treatment and larger recall gains on placebo. None of the 20 comparisons survived adjustment. We already knew that the sponsor had reported a missed primary efficacy endpoint at 48 weeks in phase 2. The [question for the study team](pri002/clarification.md) concerns exposure in the earlier trial.

**Ask the [GENIAL investigators](genistein/share.md) about the cognitive data.** All nine reconstructed group differences favored genistein. Eight treated group averages still declined. The [trial analysis](genistein/README.md) identifies which denominators, cutoffs and endpoints need checking. Neither a urinary biomarker nor a positive bone-density trial can validate a cognitive effect.

**Require performance on other donors.** [Separate ParticleGAN fits](current_v17/SEPARATE.md) recovered more of the training difference. They still missed the empirical benchmark on new donors. The [shared report](../../RESEARCH.md) includes both the joint cell survival test and the miR-132 transfer test. [Replay those tables](export_rounds.py) with `python -B research/treatment/export_rounds.py` from the project root.

**Measure supporting cells alongside neurons.** On [133 matched drugs](morphology/README.md), chemistry and image neighbors each selected saxagliptin. The combination missed all five slots. The first measured minimum across six counts ranked later joint responses best. The exposure gap limits translation.

**Check the human drug list privately.** We reproduced the plotted survival curves, but the public values under one definition of adjusted significance select four of the twelve named drugs across all four analyses. Hold off using that list as treatment labels. [Analysis](claims/README.md) · [Draft for the study team](claims/clarification.md)

**Keep saracatinib as a low-exposure laboratory question.** In one human cortical neuron line, 10 nM during amyloid challenge closed about 76% of the sodium-current gap to control. In the year-long Alzheimer’s trial, mean CSF concentration in 13 treated participants at week 52 was 4.3 nM. The randomized trial found no significant benefit on its primary metabolic endpoint or clinical measures. The unresolved question is whether the electrical effect survives at 2 or 5 nM. CSF is an imperfect proxy for drug at a synapse. [Electrical study](https://doi.org/10.1002/alz.14044) · [Trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC6646979/) · [Exposure analysis](https://github.com/difflabai/alz-perturb-gan/pull/147)

## What changed after inference

In [227 compounds tested in rat neuron and glia cultures](glia/README.md), the top five by neuron response all repeated for neurons alone. None passed the joint neuron, microglia and astrocyte rule. A model using chemistry and targets found two in five, tying a simple count-based rule. Losmapimod and AZD1981 passed in all three reserved repeats. The three US oral ingredient matches that passed in two repeats were tested at 13 to 544 times the label examples’ mean total parent plasma peaks. No new drug clears the human functional and exposure checks.

In the [masked test of 225 compounds](kinases/README.md), dasatinib ranked first for Fyn and Src. It was the sole qualifying Fyn hit, shared with a simple family rule. Its whole-cell Fyn IC50 was 4.7 nM. The highest CSF measurement in the five-person combination study was 1.10 nM. That leaves human neuronal engagement unresolved and gives no reason to switch drugs. The same ranking found four of six reported Src hits in five picks, with an uncertain advantage over a family rule.

In a [new neuronal comparison](current_v17/README.md) using 540 donors, CellGemma matched the saracatinib molecule 27/27 times and its concentration 9/27 times. The current v17 ranking correctly ordered 6 of 12 pairs of favorable and adverse exposures. The direct principal-component mean ordered 8 of 12. Neither qualified. Nifuroxazide led the generated ranking but still lacks evidence for useful exposure in an intact brain. Across [34,009 genes](current_v17/FULL_RNA.md), separate fits had 13.2% higher squared error than the strongest simple reference on held donors.

**CellGemma could not choose a concentration.** We ran 60 new predictions on two microglia profiles, including 12 blanks. Responses ended naturally but contained a median of just four distinct recognized genes. The response matched the right exposure in 13 of 48 comparisons across seeds, including only 4 of 18 for the three saracatinib levels combined. None of the 48 changes exceeded the blank gap on both references. Even the injury comparator looked favorable in five of six batches. [Rerunning at 8,192 tokens](length/README.md) reproduced every response exactly. Of 501 recognized signed gene mentions, only one was negative.

| Exposure | Batches positive on both RNA references | Interpretation |
| --- | ---: | --- |
| Saracatinib, 2 / 5 / 10 nM | 3 / 5 / 5 of 6 | No reliable dose choice |
| Efavirenz / 8-hydroxyefavirenz, 10 nM | 5 / 4 of 6 | RNA does not resolve the metabolite hazard |
| Memantine, 10 nM | 4 of 6 | Functional evidence came from a different concentration |
| Atorvastatin, 10 nM | 5 of 6 | A favorable RNA score can coexist with neurite harm in another assay |
| GNE-3511, 10 nM | 4 of 6 | Structural evidence starts at much higher exposures |

**The tau ensemble recognized a training example.** We reran the three saved [structure networks](../../paper_watch/drug_screen/README.md) on all six molecules. They predict the worst of two tau and ATP measurements at nominal 5 µM in a single donor’s neurons, without dose input. A positive joint margin means both thresholds clear. For the three matching parents we use the archived prediction from the fold that excluded the chemical family. The all-data replay includes these parents in training. [All scores, including ridge and the two assay readouts](tau.csv)

| Parent | All-data margin | Family-held-out margin | Measured repeat hit |
| --- | ---: | ---: | --- |
| Atorvastatin | +0.62 | −1.12 | Yes |
| Efavirenz | −1.49 | −0.88 | No |
| Memantine | −1.92 | −1.44 | No |
| Saracatinib / 8-hydroxyefavirenz / GNE-3511 | −1.74 / −1.39 / −2.85 | Unavailable | Unknown |

The saved network missed the measured atorvastatin hit when its family was held out. Even the measured hit is an inadequate selection rule. Atorvastatin impaired neurite growth before cell counts fell in a separate assay. Efavirenz ranked sixth in its held-out fold but missed the tau threshold. Its metabolite injured rat neuronal spines at 10 nM. Keep the parent and metabolite together for safety assessment. [Atorvastatin counterexample](../../paper_watch/drug_screen/neuronal_tolerance/README.md) · [Efavirenz evidence](../../paper_watch/functional_rescue/EFAVIRENZ.md) · [Metabolite experiment](https://pubmed.ncbi.nlm.nih.gov/22984227/)

## Did a second neuronal biomarker strengthen the case?

The [independent human neuron comparison](mir132/README.md) found no qualifying RNA response among the tau network’s top ten new chemical structures. None of the five measured tau and ATP hits in the overlap also passed the miR-132 criterion. Digoxin and ouabain, previously known RNA hits, showed low ATP and low surviving-cell counts in the other screens. Keep function and survival ahead of agreement between biomarkers. The 10 µM saracatinib well cannot resolve the electrical question at low exposure.

## Could we predict which drugs reach the brain?

In a [whole-drug exposure test](brain_exposure/README.md), the structure model's first five picks all cleared a human spinal-fluid ratio threshold. Each comparator had three. Only 22 of the 32 estimates were within a factor of three. Use measured concentrations to choose the next functional experiment. Dichlorophene, the only initial hit shared by the amyloid and tau screens, failed a later tau and cell-health check.

## Limits on any further saracatinib work

[EC5026 replication](ephx2/share.md) has priority. If a separate study is already evaluating saracatinib, compare free exposure at nominal 2, 5 and 10 nM in multiple independent human neuronal donors. Include injury alone, drug alone, vehicle and a functional reference. Use sodium current as the primary measurement and check synapses, firing and viability in parallel. Establish a useful effect against blinded control variability before reading treatment identities. Stop if a benefit requires 10 nM or if apparent recovery accompanies loss of cells or abnormal firing. A deliberate post-injury experiment would also need to show the initial deficit before treatment.

Use [memantine](../../paper_watch/functional_rescue/README.md) as a structural reference at its tested exposure. GNE-3511 preserved synapses at 0.78 µM in a separate screen. It supplies a laboratory comparator with uncertain human brain exposure. The earlier ParticleGAN synapse ranking found one confirmed hit in five picks, with three unknowns. A direct structural score found two, with all five reported. Keep the direct measurement as the baseline. [Synapse study and held-out comparisons](https://github.com/difflabai/alz-perturb-gan/pull/146)

## Inputs

The [PsychAD microglia slice](https://cellxgene.cziscience.com/collections/84ce6837-548d-4a1f-919f-0bc0d9a3952f) contains dorsolateral prefrontal cortex cells. We summed counts per person, calculated log1p counts per 10,000 and alternated the ordered Alzheimer’s donor codes into groups of 163 and 162. The PsychAD reference uses all 325 cases minus 260 controls and overlaps the prompts. The second is the archived [SEA-AD angular gyrus immune contrast](../../cellgemma-alz/p2b_seaad_sig.py) of high versus absent Alzheimer neuropathologic change. Neither is a neuronal drug-response measurement. To rebuild the profiles, supply the pinned PsychAD H5AD slice as the positional argument to `profiles.py`. The exporter checks its SHA-256.

## How to read the scores

This was a retrospective check of specific compounds. Existing results influenced panel selection. There were no new biological observations. The earlier [study protocol](../PROTOCOL.md) still governs a future test on unseen outcomes.

* Run [Google CellGemma E4B](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76) in bfloat16 with its Tahoe drug prompt and expression decoder. Each input is an average expression profile outside the model's original perturbation setting. Rank the top 1,000 expressed genes in the source and in the source shifted by the Tahoe mean. Supply the name, SMILES and nominal µM in [the panel](panel.json). Chemical identifiers refer to the structures submitted. A parent structure does not reproduce a formulation, tissue distribution or metabolism.
* Each batch uses one profile and one sampling seed (61, 127 or 293), rotating positions. Two identical synthetic blanks specify “none”, empty SMILES and zero concentration. They estimate how much the model varies when asked the same question twice. They are not biological vehicle controls. Truncate at 320 generated tokens, discarding the last word if it could be incomplete. Capping changes both gene coverage and the length features used by the decoder. Treat capped sequences as prefixes.
* Decode the signed genes into expression residuals relative to the shared mean. Project onto the negative of each reference vector scaled to unit length on available genes. Subtract the two blanks’ mean projection within that batch. Positive means movement opposite the reference relative to these prompts. The **blank gap** is the absolute difference between the two blank projections. Count a batch only when the change exceeds that gap on every reference. This is a descriptive noise check with two blanks. It gives neither a significance test nor a probability of benefit.
* Separately ask whether a response identifies its exposure. Center each active panel by subtracting its across-exposure mean vector. Match each centered response to the closest mean response from the other two seeds for that profile by cosine similarity, counting ties as misses. Similarity can reflect compound names, structure, concentration and generation artifacts. It does not establish accuracy.
* [Raw generations](draws/) · [Decoder projections](scores.csv) · [Paired changes](paired.csv) · [Medians and counts](summary.csv) · [Exposure matches](matches.csv) · [Disease model code](targets.py)

## Replay

From this directory, use Python 3.11 in a separate environment. The CPU check needs only the pinned Tahoe decoder files from Hugging Face and the files in this repository. It rebuilds the prompt digests, runs the saved local models, decodes the cached generations and compares all numerical tables. The recorded run used PyTorch 2.14.1+cu130 and RTX A6000 GPUs. Hugging Face access to the model is needed on a cold cache.

```sh
python -m pip install -r requirements.txt
python -B score.py --check
```

To generate again, work in a copy of this directory with the relevant `draws/` directory moved aside. Run `python -B generate.py` on a suitable GPU and repeat scoring without `--check`. Existing batches are reused after checking their configuration. Exact sampled strings can vary with the software and GPU. The [profile exporter](profiles.py) is optional. The input profiles are included.

## Earlier attempts

The [index of 117 earlier research PRs](previous.csv) links to the report at each archived head commit as well as the original review. The branch snapshot is from 11 December 2026. This PR starts from `main`. Its inputs include earlier data, findings and hypotheses. Use the number of participants, trials or independent measurements as appropriate. Each can appear in multiple reports.

### Where the evidence overlaps

| Current question | Earlier reports | What overlaps |
|---|---|---|
| [Preserving both cognition and everyday function](rivastigmine/README.md) | [#90](https://github.com/difflabai/alz-perturb-gan/pull/90) [#91](https://github.com/difflabai/alz-perturb-gan/pull/91) [#101](https://github.com/difflabai/alz-perturb-gan/pull/101) [#158](https://github.com/difflabai/alz-perturb-gan/pull/158) [#162](https://github.com/difflabai/alz-perturb-gan/pull/162) | The same 198 Korean participants or subsets appear repeatedly. The [current release comparison](monitoring/PROTOCOL.md) starts with the exact development and test groups of PR 90. |
| [Saracatinib and exposure](current_v17/README.md) | [#49](https://github.com/difflabai/alz-perturb-gan/pull/49) [#146](https://github.com/difflabai/alz-perturb-gan/pull/146) [#147](https://github.com/difflabai/alz-perturb-gan/pull/147) | The earlier screen and exposure work already motivated testing lower concentrations. Repeated use of the compound or the NCT02167256 trial does not supply additional measurements. |
| [PRI-002 and memory](pri002/README.md) | [#155](https://github.com/difflabai/alz-perturb-gan/pull/155) [#156](https://github.com/difflabai/alz-perturb-gan/pull/156) | Both previous reports examined the same phase 1b source. Separate learning a list, delayed recall and drug exposure. |
| [miR-132](mir132/README.md) | [#146](https://github.com/difflabai/alz-perturb-gan/pull/146) [#147](https://github.com/difflabai/alz-perturb-gan/pull/147) | The earlier reports also cite the associated screening study. A compound appearing in several screens can count only once within the same measured endpoint. |

This is a guide to the main overlaps. A shared citation can supply background only. Different citations can also describe the same participants. Use the study methods and source identifiers before combining evidence.
