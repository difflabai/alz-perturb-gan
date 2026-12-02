# What an effective Alzheimer’s drug looks like in these experiments

**Human neurons exposed to amyloid retained longer axons with memantine.** The published means were 81 µm in the control cultures, 35 µm with amyloid and 60 µm with amyloid plus memantine. Those extra 25 µm close about **54% of the difference** between injured and control cultures. Axons carry signals between neurons. Preserving their length is closer to what we want from a treatment than a change in a single protein. The authors measured different cultures at the end of the experiment, so the result establishes partial structural preservation. It cannot tell how much an individual axon regrew. The experiment used nominal 5 µM memantine, added after one hour of amyloid exposure, and followed the cultures for another 72 hours. The authors report seven observations per group for length and an injury-versus-treatment p value of 0.0127. [Gallo et al., Figure 1E](https://pubmed.ncbi.nlm.nih.gov/39077965/)

**Our frozen network missed memantine and selected efavirenz.** Memantine is an existing Alzheimer’s treatment we deliberately chose to check the screen. Efavirenz is an existing drug with early evidence that it changes brain cholesterol turnover. The latter is now a named experimental lead with a prospective biomarker prediction and a specific neuronal safety question. Neither result establishes the network's ability to discover effective treatments. [Efavirenz evidence and dated prediction](EFAVIRENZ.md) · [Original ranking study](../drug_screen/README.md)

![Axon length was 81, 35 and 60 µm across the control, injury and treated groups. Oxidative stress fell in all 19 donors and calcium in 15.](functional_results.png)

## What patients experienced

In a randomized trial of 404 people with moderate-to-severe Alzheimer’s already taking donepezil, people assigned memantine lost an average of **2.0 points** over 24 weeks on a 54-point scale of everyday activities. People assigned placebo lost **3.4 points**. The difference was 1.4 points (p = 0.03). On a 100-point cognition scale, scores changed by +0.9 and −2.5, respectively. Both groups lost daily function on average. These results support modest symptomatic benefit in this population. [Tariot et al.](https://pubmed.ncbi.nlm.nih.gov/14734594/)

Two other trials put the size and consistency of that benefit in perspective. The 295-person DOMINO-AD trial found average memantine advantages over 52 weeks of 1.2 points in cognition and 1.5 in daily function. Both point estimates were below that trial's prespecified thresholds for clinical importance. A separate 350-person trial of memantine alone found no significant week-24 benefit on either prespecified primary measure. The prescribing information lists dizziness, headache, confusion and constipation among common adverse reactions. These studies do not establish prevention or recovery of lost independence. [DOMINO-AD](https://www.nejm.org/doi/full/10.1056/NEJMoa1106668) · [Van Dyck et al.](https://pubmed.ncbi.nlm.nih.gov/17545739/) · [Prescribing information](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=6906b0b4-1944-40f0-844a-e0db72ba4675)

## Which cell measurements picked up the effect?

The network ranked memantine 29th of 303 in its held-out chemical-family fold. Only the first ten were selected. Its measured tau Z scores were about −1.93 and +0.07. Both ATP measurements cleared the viability cutoff. The tau rule would have excluded a drug with documented patient benefit. Other mechanisms could still produce useful tau hits. [Frozen ranks and outcomes](results.json) · [Tau-screen thresholds](../drug_screen/PROTOCOL.md)

We then froze the rest of the clinical reference set before checking the ranks. The screen included all three established cholinesterase inhibitors. Donepezil ranked 77th of 303, rivastigmine 117th of 304 and galantamine 161st of 304. **All four symptomatic treatments missed the measured tau-plus-viability rule and the neural network's shortlist.** Ridge and chemical neighbors also selected zero of four. At a top-ten cutoff in a roughly 300-drug fold, random picks would usually miss all four too. This small reference set identifies a blind spot in the screening criterion. It does not measure general model sensitivity or the efficacy of the untested shortlist. [Frozen reference panel](PROTOCOL.md) · [All three models’ ranks](results.json) · [FDA clinical reference](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2024/761248Orig1s000AdminCorres.pdf)

Caneus and colleagues measured individual cells' electrical activity after 24 hours of co-treatment. Below are the group means digitized from the published bars. The gap closed is (treated − injured)/(control − injured). A value above 100% means firing rose above the control mean. Extra firing can be abnormal.

| Drug and nominal concentration | Control, Hz | Amyloid, Hz | Amyloid + drug, Hz | Firing-rate gap closed |
| --- | ---: | ---: | ---: | ---: |
| Donepezil, 1 µM | 2.84 | 1.22 | 4.04 | 175%, overshoot |
| Saracatinib, 0.01 µM | 2.84 | 1.21 | 2.49 | 78% |
| Memantine, 5 µM | 2.84 | 1.21 | 2.46 | 77% |
| Rolipram, 1 µM | 2.87 | 1.21 | 2.25 | 63% |

The memantine firing-rate contrast was labeled nonsignificant in Figure 5C. Its action-potential amplitude closed about 82% of its gap. The sodium-current magnitude and spontaneous spike amplitude overshot control. The near-identical patch-clamp control means across figures preclude counting them as four independent replications. In a 159-person, 52-week randomized trial in mild Alzheimer’s, saracatinib showed no significant benefit on the primary brain-metabolism outcome or secondary measures of cognition or daily function. Its firing-rate result in the dish was almost identical to memantine's. This readout can detect a change in cells, but that change alone cannot select the drug that helps patients. [Caneus et al., Figures 2, 4, 5 and 6](https://pubmed.ncbi.nlm.nih.gov/39438515/) · [Saracatinib trial](https://pubmed.ncbi.nlm.nih.gov/31329216/) · [Digitized readouts and plotting bounds](electrophysiology.csv)

The prespecified microelectrode-array comparison gave a further design check. Each group's pre-stimulation baseline is set to one. The three post-dose means below are on that relative scale. The final column divides post-dose by post-stimulation within each group to show how much stimulated activity persisted. This is a secondary ratio of plotted means.

| Drug | Control | Amyloid | Amyloid + drug | Raw gap closed | Retained activity, control / injury / treatment |
| --- | ---: | ---: | ---: | ---: | --- |
| Donepezil | 2.20 | 0.89 | 2.28 | 107% | 1.73 / 0.62 / 1.27 |
| Saracatinib | 3.17 | 1.07 | 1.57 | 24% | 2.24 / 0.65 / 0.99 |
| Memantine | 1.19 | 1.34 | 1.90 | No raw injury gap | 0.97 / 0.74 / 1.40 |
| Rolipram | 1.83 | 1.10 | 1.73 | 86% | 1.16 / 0.67 / 1.38 |

In memantine's array panel the amyloid group had higher post-dose firing than controls. The groups had already differed after stimulation and before dosing. A fraction of a lost control response is undefined here. In a related experiment by overlapping investigators, firing fell after amyloid exposure and was higher at 1, 24, 48 and 72 hours after adding memantine. The figure has one amyloid-only time point and 39–78 electrodes per condition. The missing untreated time course and changing electrodes prevent assigning the whole subsequent rise to drug-induced recovery. The 72-hour response also exceeded the earlier stimulated mean. [Array comparison and figure-reading amendment](PROTOCOL.md) · [Longitudinal experiment, Figure 3B](https://pubmed.ncbi.nlm.nih.gov/39077965/)

## Can an early measurement forecast the response of a new donor?

We transcribed all 19 paired donor lines from Zivko and colleagues, including every increase. Twelve donors had Alzheimer’s and seven were cognitively unimpaired. We trained a one-feature ridge regression to predict the 24-hour response from the one-hour response to memantine. Each fit excluded the entire donor being predicted. The paper compared one-hour co-treatment and 24-hour pretreatment followed by a challenge. These paired conditions use the same donor line in different cultures. They are not serial readings from a single neuron. [Donor study, Figures 2C and 3C](https://pubmed.ncbi.nlm.nih.gov/42444751/) · [Input measurements](donors.csv) · [Every held-out prediction](held_out.csv)

| After 24-hour pretreatment | Calcium response to stimulation | Oxidation-sensitive fluorescence |
| --- | ---: | ---: |
| Mean change with memantine | −9.85% | −26.05% |
| Donors with a reduction | 15 of 19 | 19 of 19 |
| Individual changes | −39.00% to +6.44% | −72.21% to −4.23% |
| Two-sided sign test, Holm-adjusted p | 0.0192 | 0.00000763 |
| Error predicting zero change, percentage points | 11.44 | 26.05 |
| Error predicting the other donors' mean | 10.12 | 12.06 |
| Error using the one-hour measurement | 7.79 | 9.94 |
| Error reduction versus the mean, 95% interval | 2.32 (−0.68 to +5.21) | 2.12 (−1.50 to +6.24) |
| Held-out rank correlation for the trained regression | 0.55 | 0.51 |

The oxidative-stress assay detected a consistent group response. The early measurement improved average accuracy on both endpoints, but both intervals included zero. The prespecified criterion for predicting an individual donor's response failed. The intervals resample paired donor errors conditional on the fitted models. Nineteen donors from one study leave substantial uncertainty about another lab or population. The two assays measure cell responses to imposed stress. The study did not pair the cell responses with those donors' clinical outcomes. [Protocol](PROTOCOL.md) · [Machine-readable results](results.json)

## How much of the drug reached the brain?

Memantine was measurable in cerebrospinal fluid from people taking it for Alzheimer’s disease. The reported nonzero group means at four sampling times were about 47–92 ng/mL, or **0.26–0.51 µM** using the free-base mass of 179.3 g/mol. The 5 µM electrical experiments and 50 µM oxidative-stress experiment used nominal concentrations about 10–19 and 98–192 times those means, respectively. Total lumbar CSF, free drug near a synapse and nominal drug in culture medium are different quantities. These measurements support brain access and leave the exposure needed to preserve human neuronal structure and activity open. The donor study tested cytotoxicity in one control line and one Alzheimer’s line. [Measured human concentrations, Table 1](https://pubmed.ncbi.nlm.nih.gov/31555132/) · [Donor assay conditions](https://pubmed.ncbi.nlm.nih.gov/42444751/)

## Reproduce

From this directory, run the commands below with Python 3.11, NumPy, SciPy, Pillow and Poppler's `pdfimages`. The first command uses the committed transcriptions and the previously frozen rankings. The second reads the authors' archived PDF on disk, verifies its checksum and measures the bar positions. It reports approximate values and the effect of moving each bar by four image pixels in either direction. These sensitivity bounds describe reading the figure. Biological uncertainty requires the underlying experimental-unit data.

```sh
python analyze.py
curl -fL https://pmc-oa-opendata.s3.amazonaws.com/PMC11496884.1/PMC11496884.1.pdf -o /tmp/PMC11496884.1.pdf
python digitize.py /tmp/PMC11496884.1.pdf
```

The chart can be regenerated with `python plot.py` using Matplotlib. Run `python -m pytest paper_watch/functional_rescue/test_analysis.py` from the repository root to check the donor holdout, transcription means, drug ranks and gap calculation.

The donor labels are the anonymous line labels in the public figures. The donor values are the printed signed percentages read from the original PDF images on pages 6–7. Their four column means reproduce the published figure means to their displayed precision. All 76 transcribed values also agree with their labeled bar ends within four image pixels. To repeat that check, pass `--donor-pdf /path/to/PMC13357697.1.pdf` to the digitization command. Source SHA-256 values were `36d4bfd5934e56c02ae4422adaec8b413452298eff658150e30966a487539080` for the donor paper and `6e11a3a5ecbd25bfc0f32948053e0289375e72664380340ceb4947601ee246eb` for the longitudinal/axon paper. [Archived donor paper](https://pmc-oa-opendata.s3.amazonaws.com/PMC13357697.1/PMC13357697.1.pdf) · [Archived axon paper](https://pmc-oa-opendata.s3.amazonaws.com/PMC11633364.1/PMC11633364.1.pdf)
