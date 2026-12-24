# JEPA, ParticleGAN and available medicines

24 December 2026 · Research handoff · [Model study](README.md) · [Medicines review](../available_medicines/README.md)

**For the next Alzheimer’s experiment**, keep standard oral donepezil as a low-cost reference. A useful comparison would ask whether people can obtain and stay on galantamine and preserve more everyday skills at equal patient cost. The most useful immediate evidence is the missing follow-up in the existing direct trials. We found no reason to make a CLEC5A edit simulation the basis of a treatment choice.

## Did the encoder help?

No. The original critic used principal components (PCA). We trained a small masked cell encoder on training donors only, froze it during generation and compared it with PCA. A second experiment included raw counts and masked reconstruction. The scoring used actual gene profiles from people left out of fitting.

| Three-fold result across 37 development donors | Profile error, lower is better |
|---|---:|
| One mean of training donors, ignoring stage | **0.17892** |
| ParticleGAN with raw-count critic | 0.19264 |
| ParticleGAN with PCA | 0.25378 |
| ParticleGAN with frozen JEPA | 0.28039 |
| ParticleGAN with masked reconstruction | 0.30049 |

JEPA’s error exceeded PCA’s for all 37 people after averaging seeds. Its between-seed variation in the pathology contrast was 2.66 times as large. A separate rerun of the historical design also lost to PCA. Four of five new JEPA seeds reproduced higher CLEC5A at High pathology. The archived PCA models did so in five of five. The separate sealed cohort stayed closed.

The [most revealing check](GEOMETRY.md) changed only the encoder judging the same generated cells. The apparent advantage in the generator’s own representation disappeared. A low prediction error inside one encoder cannot certify biological plausibility. In [another human cohort](MARKER.md), CLEC5A was detectable in a larger fraction of microglial nuclei in Alzheimer’s disease. We have no evidence here that lowering it would preserve memory.

[Benchmark and uncertainty](BENCHMARK.md) · [Decision criteria](results/decision.json) · [Code and replay](REPLAY.md)

## Which accessible options are worth studying?

No new use met all the [research criteria](../available_medicines/PLAN.md). We checked patient counts, earlier trial definitions, missing outcomes, adverse events and [52 marketed formulations](../available_medicines/extension/PRODUCTS.md). This review prioritizes research. It cannot guide individual medication changes.

| Decision | Observation that matters |
|---|---|
| [Symptomatic treatment](../available_medicines/AD.md) | Among people already on donepezil with moderate to severe Alzheimer’s, continuing treatment gave 3.0 points less impairment on a 60-point scale at a year compared with withdrawal. That fell below the trial’s 3.5-point threshold. Starting treatment is a separate question. |
| [Galantamine vs donepezil](../available_medicines/extension/direct/README.md) | The [UK trial](../available_medicines/extension/direct/UK.md) found 0.21 points less decline on galantamine over a year, on a 60-point activity scale. The approximate 95% interval was −1.80 to +2.22. Only 149 of 188 finished. A small Japanese comparison pointed toward donepezil. Neither superiority nor equivalence is established. |
| [Prevention](../available_medicines/PRESSURE.md) | A program for people with uncontrolled hypertension found fewer all-cause dementia cases. It does not isolate one drug or show an Alzheimer-specific effect. Check drug differences at comparable blood pressure. |
| [Low-cost supplements](../available_medicines/extension/tolerability/RESVERATROL.md) | Resveratrol’s functional result depends on how follow-up is analyzed. The registry lists diarrhea in 26/64 vs 7/55 people. Reconcile the records before pursuing the signal. |
| [Repeated COPD flare-ups](../available_medicines/COPD.md) | In selected higher-risk people, an azithromycin add-on reduced the share with a treated flare by about 11 per 100 in a year. Hearing, rhythm and antibiotic resistance limit its use. |
| [Clinical fractures](../available_medicines/BONE.md) | With oral alendronate, 4.61 fewer women per 100 with a prior vertebral fracture had a new clinical fracture over three years. After hip fracture repair, the difference for IV zoledronic acid was 4.45 fewer people per 100 over a median 1.9 years. Compare access and completion for people eligible for both routes. |

## What belongs where?

Keep the encoder, donor splits and [outside checks](ENCODER.md) in this Alzheimer’s research project. For a future collaboration, one person could own those components and another could own ParticleGAN training, count sampling and checkpoint replay. No assignment is implied. Move shared code into ParticleGAN only after another project validates the interface. Joint encoder tuning, spatial conditioning and cross-scale alignment remain untested.

The 70 new fits used **24.2 process-hours in total**, with jobs running concurrently on shared CPUs and two RTX A6000 cards. A 50-feature half-precision cache at 150 million cells would require 15 GB per encoder. That estimate excludes the source data, training and other overhead. Scaling would still require streamed batches. [Architecture and compute details](ARCHITECTURE.md)

Before using a model to prioritize another medicine, require a blinded comparison against simple evidence on **entirely held-out drugs** with measured function at tolerable exposure. A computer-generated RNA shift cannot establish patient benefit. Code and aggregate results are public. Individual records, cell profiles, generated samples and weights remain outside Git.
