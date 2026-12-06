# How much does methylphenidate relieve apathy in Alzheimer’s disease?

In ADMET 2, clinicians rated apathy as improved in 39/89 people taking methylphenidate and 32/91 taking placebo at six months. The 8.7-per-100 difference was uncertain (95% CI −5.5 to 22.4). A separate symptom measure showed a modest average benefit.

## What changes the treatment decision?

ADMET randomized 60 people with Alzheimer’s disease and apathy. After six weeks, the clinician rated at least minimal improvement in 16/28 assessed on methylphenidate and 8/29 on placebo. The pilot’s mean Apathy Evaluation Scale difference was −2.5 points (95% CI −6.5 to 1.6). Its Neuropsychiatric Inventory (NPI) apathy outcome favored treatment by 1.8 points. The global responder count includes minimal improvement, a lower threshold than moderate improvement. [ADMET trial, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC3902018/)

ADMET 2 randomized 99 people to methylphenidate and 101 to placebo. The target dose was 10 mg twice daily. Participants had mild-to-moderate Alzheimer’s disease and frequent or severe apathy. The trial excluded major depression, recent significant unintentional weight loss and uncontrolled medical conditions that precluded treatment. At six months the NPI apathy score improved 1.25 points more on its 0–12 scale (95% CI 0.47 to 2.03). The coprimary proportional-odds estimate for clinician-rated improvement was 1.90 (95% CI 0.95 to 3.84). Sixteen of 89 versus 12 of 91 were at least moderately improved. Ten people in each randomized group lacked the six-month global rating. Assigning those missing ratings every possible status yields −2.2 to +17.8 more improvers per 100 in the randomized sample. The published analyses found no clear advantage in cognition or quality of life. [ADMET 2, Table 2 and secondary outcomes](https://jamanetwork.com/journals/jamaneurology/fullarticle/2784538) · [Registered results](https://clinicaltrials.gov/study/NCT02346201?tab=results)

Participants receiving methylphenidate lost 2.8 lb more on average over six months (95% CI 0.7 to 4.9). Falls were reported by 10/98 monitored on methylphenidate and 6/101 on placebo. The individual overlap of symptom improvement and falls is unknown. The practical research signal is a reduction in apathy severity in this selected population. A treatment decision about daily independence would require direct evidence of sustained functional benefit alongside weight and fall outcomes. [ADMET 2 safety analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC11265565/) · [Clinical contrasts and missing-rating bounds](clinical.csv)

## What could the earlier trial predict?

The model predicted 47 of 89 would improve, compared with 39 observed. Halving the pilot log odds ratio predicted 45 and gave the best simple score on both measures. Using only the earlier trial, ParticleGAN predicted 39. The later placebo group improved more often, and adjusting to its response rate increased the model’s error. The change from six weeks to six months also limits transfer.

The earlier trial’s two arm counts and the later trial’s control count were available at forecast time. Only the later treated count was held out of the calculation. The alternative forecast omitted the later control count. Both sets of forecasts were committed before scoring. All results were publicly available when the studies were chosen. [Trial inputs](design.json) · [Frozen count distributions](https://github.com/difflabai/alz-perturb-gan/commit/56795794f198831dbc798c02292e97cdbb322578) · [Protocol](PROTOCOL.md)

| Forecast with later control available | Expected treated count | 95% predictive count range | Count log loss | Individual Brier loss |
| --- | ---: | ---: | ---: | ---: |
| Earlier treated risk | 50.6 | 32–68 | 3.932 | 0.263277 |
| Transfer risk difference | 56.9 | 32–80 | 4.475 | 0.286423 |
| Transfer risk ratio | 64.5 | 30–89 | 4.508 | 0.328059 |
| Later control risk alone | 31.4 | 20–44 | 3.511 | 0.253397 |
| Transfer log odds ratio | 57.3 | 31–78 | 4.524 | 0.288326 |
| Half earlier log odds ratio | 44.8 | 27–62 | 3.325 | 0.250433 |
| Linear regression | 50.6 | 19–79 | 4.033 | 0.263269 |
| Observed-data kernel | 49.9 | 25–76 | 3.784 | 0.261219 |
| ParticleGAN primary | 46.7 | 27–67 | 3.502 | 0.253691 |
| ParticleGAN challenger | 46.7 | 27–67 | 3.502 | 0.253691 |

The count log loss is the negative log probability of the exact observed count. The Brier loss scores the mean event probability for each participant. Lower values are better. The model trained on eight prior drug programs in the other two disease areas and reused four ALZ Unified v17 checkpoints on ParticleGAN 0.16.2. Both settings gave the same projections to recorded precision. The source’s standardized log odds ratio was within the training range. Across simulated source effects, 85.8% were inside. People in the new trial supplied no training examples. [Training cohorts and recipe](../vitamin_d_transfer/PROTOCOL.md) · [Support check](support.json) · [Results with and without the later control](scores.csv)

The predictive ranges allow for sampling in the three known arms and binomial variation among the later treated participants. They omit differences in treatment effect between settings beyond those represented by each rule. For an illustrative five-per-100 absolute benefit, ParticleGAN assigned 88.4% probability, conditional on its assumptions. That number can be overconfident. The separate clinical intervals use the actual randomized groups. [Model-based threshold probabilities](forecasts.csv) · [Thresholds against the observed contrast](thresholds.csv)

The original integration used 2,048 Sobol points. After the hip-fracture tail miss, we independently integrated the same predictions with increasing orders of Gauss–Jacobi quadrature in all three projects. At 64 nodes per arm, the primary count log loss was 3.506, compared with the frozen approximation of 3.502. The model comparison on the two prespecified scores gave the same decision. [Numerical sensitivity](quadrature.csv) · [Advancement result](decision.json)

## Reproduce

From the repository root, run the following commands with the pinned dependencies. Both forecast commands run without the later treated results. The later evaluation and quadrature sensitivity use the observed count.

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B research/baseline_risk_transfer/forecast.py
python -B research/baseline_risk_transfer/without_local.py
python -B research/baseline_risk_transfer/evaluate.py
python -B research/baseline_risk_transfer/quadrature.py
python -B research/verify_formulation.py --check-pypi
```
