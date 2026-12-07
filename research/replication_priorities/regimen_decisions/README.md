# Does a rivastigmine patch improve tolerability enough to change the choice of formulation?

The 24-week IDEAL trial found nausea in 21/291 people using the 9.5 mg/24 h patch and 68/294 assigned capsules titrated to 6 mg twice daily. Vomiting affected 18/291 versus 50/294. Each regimen improved the mean ADAS-Cog score by 1.6 points relative to placebo. An independent Chinese double-dummy trial found a smaller gastrointestinal difference and more local itching with the patch. [IDEAL trial](https://pubmed.ncbi.nlm.nih.gov/17380489/) · [IDEAL adverse-event counts, table 2](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=29481887-34eb-460a-bd7f-b8755473065a)

| Outcome in the Chinese trial | Patch | Capsules | Difference per 100 (95% CI) |
|---|---:|---:|---:|
| Nausea | 20/247 | 32/251 | −4.65 (−10.12 to +0.77) |
| Vomiting | 19/247 | 31/251 | −4.66 (−10.04 to +0.67) |
| Itching at the application site | 27/247 | 7/251 | +8.14 (+3.77 to +12.87) |
| Stopped for an adverse event | 32/248 | 30/253 | +1.05 (−4.78 to +6.90) |

The registry reports the first three outcomes as nonserious events with no serious nausea entry. The last row uses randomized participant flow. The cognitive comparison was 0.1 ADAS-Cog points (95% CI −1.2 to 1.5). Its upper limit exceeded the prespecified 1.25-point noninferiority margin. Mean daily-function changes were −1.9 and −1.7 points in the respective per-protocol groups. For someone limited by gastrointestinal symptoms, the route offers a concrete tradeoff. The trials leave uncertainty about cognitive equivalence and whether a switch prevents treatment discontinuation. [Registered outcomes and participant flow](https://clinicaltrials.gov/study/NCT01399125?tab=results) · [Chinese trial](https://pubmed.ncbi.nlm.nih.gov/27012596/)

An exploratory sensitivity analysis counts each person reporting nausea once and each person reporting itching once. At the observed rates, the patch and capsule balance if one case of itching is weighted 0.57 times as heavily as one case of nausea. Giving them equal weights yields 3.49 more weighted events per 100 on the patch, with a conservative 95% interval from 14.56 fewer to 21.40 more. These illustrative weights leave cognition, vomiting and other outcomes outside the calculation. [Weights and uncertainty](weighted_burden.csv) · [Inputs](burden_pair.csv)

## External risk prediction

| Method | Source-only active risk | Active risk using the external comparator | Forecast error per 100 (95% interval) |
|---|---:|---:|---:|
| Equal risk in both arms | — | 12.75% | +4.65 (-4.44 to +13.56) |
| Source trial counts | 7.22% | 3.64% | -4.46 (-10.53 to +0.78) |
| ParticleGAN primary | 6.91% | 3.42% | -4.67 (-10.67 to +0.47) |

IDEAL alone forecast a much larger reduction in nausea than the 4.65 per 100 observed in China. Supplying the Chinese capsule risk reduced the model’s predicted difference from 16.51 fewer to 9.33 fewer per 100. It also moved its estimate of patch risk farther from the observed 8.10%. The empirical source odds ratio gave a similar result. The observed patch risk changed little between trials, while capsule risk dropped from 23.13% to 12.75%.

The first forecast uses only the development trial. The second transports its odds ratio to the observed comparator risk in the external trial. The latter risk would have to be supplied independently for a new population. Error is forecast minus observed active-arm risk. Its conservative interval propagates 97.5% exact binomial intervals for the two external arm risks while holding the source prediction fixed. A separate calculation propagates source-arm sampling uncertainty while holding the supplied comparator risk fixed. These intervals quantify sampling error under their stated assumptions. Differences in clinical setting and ascertainment can add further error. [Source-effect uncertainty](source_effect.csv) · [Sensitivity to the source estimate](source_uncertainty.csv) · [Source-only scores](direct.csv) · [All anchored forecasts and scores](anchored.csv)

## Reproduction

The comparison was specified before fitting and used published evaluation trials. Both transport settings use ParticleGAN 0.16.2 with the original ALZ Unified v17 formulation. Each arm has an independent fit on source counts with eightfold sampling of events. The readout undoes the sampling odds before averaging across seeds. The first command checks the saved results offline. With the pinned training dependencies installed, the loop reproduces each member and verifies that the installed package matches the current PyPI release. [Protocol](PROTOCOL.md) · [Source counts](development.csv) · [Evaluation counts](observations.csv) · [ALZ settings](../inputs/formulation.json) · [Requirements](../risk_readout/requirements.txt)

Run `burden.py` in the same directory to reproduce the illustrative two-outcome calculation. Each example counts both events for someone who experienced both. Four simultaneous binomial bounds give a conservative 95% interval without assuming independent outcomes within a person. The weights are examples chosen for sensitivity analysis.

```sh
root=research/replication_priorities
python3 -B "$root/regimen_decisions/evaluate.py"
for setting in primary challenger; do
  for seed in 22 251; do
    python3 -B "$root/clinical_events/train_arms.py" enriched "$setting" "$seed" --data-dir "$root/regimen_decisions" --check-pypi || exit 1
  done
done
```
