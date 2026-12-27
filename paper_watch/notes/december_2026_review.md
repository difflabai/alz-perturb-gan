# Paper watch, 9–25 December 2026

Seven submissions cover eight rounds of work. The dates below identify the
local records. The seven source notes link to the versions reviewed. Outcomes
and assertion counts come from those notes. This review adds no new runs
and changes no treatment decision.

## Which GSE289721 claim did each note address?

**14 December · Cycle 21 · [#169](https://github.com/difflabai/alz-perturb-gan/pull/169) · Scoring convention.**
The [pertscan note][pertscan] reports higher scores for five of six targets
with per-target scoring. Shared scoring gave the higher score for the sixth.
Both approaches detected all six. The note identifies an invalid control in
the first run and a borderline control for shared scoring in the corrected
run. The note records a convention of reporting both scores side by side.
The earlier assessment of the generator stands.

**18 December · Cycle 23 · [#255](https://github.com/difflabai/alz-perturb-gan/pull/255) · Limited agreement across libraries.**
The [Macro note][macro] asks whether the signals agree across four libraries.
It records little agreement and cannot separate treatment from other
differences between libraries. It explicitly declines to claim replication
from a similar percentage in the paper. The audit did not fit a generator.

The first note concerns scores within a screen. The second concerns
agreement between libraries. For the separate question of transfer between
experimental runs, see the [existing transfer report](gse289721_library_transfer.md#results).

## What remains unresolved in SEA-AD?

**9 December · Cycle 19 · [#165](https://github.com/difflabai/alz-perturb-gan/pull/165) · Partial.**
The [cosine score note][cosine] reports that both measures exceeded the
shuffled comparison in 17 held-out donors. It covered a single region and
pooled subtypes. The paper's cross-cohort result remains unverified here.
The same submission included an older HypoAD record. The
[corrected HypoAD evaluation](hypoad_microglia_readout.md#corrected-evaluation)
remains the reference for that separate study.

**11 December · Cycle 20 · [#167](https://github.com/difflabai/alz-perturb-gan/pull/167) · Negative first iteration.**
The [glial-state note][pereda] reports that the expected split between
abundance and within-state changes did not reproduce locally. The author
had access only to the abstract. The comparison used proxies in a different
region and a mixed cell population from 34 donors. The negative finding
applies only to that comparison.

**16 December · Cycle 22 · [#211](https://github.com/difflabai/alz-perturb-gan/pull/211) · Unresolved.**
The [shared-donor note][besta] records 62 observations from 35 donors.
The reported difference changed from +0.049 in the
[original comparison](seaad_lysodam_coupling_readout.md#iteration-3-ad-only-associations)
to +0.061 in the audit. The note attributes the discrepancy to how records
were matched. The note records a convention of reporting how measurements
from the same donor relate across regions. The difference remained
unresolved under both checks.
The [separate follow-up](lysodam_seaad_donor_design.md#results-on-the-original-regions)
reports 29 evaluation donors.

**21 December · Cycle 24 · [#310](https://github.com/difflabai/alz-perturb-gan/pull/310) · Partial.**
The [DAM population-shift note][dam] reports that the two measures ranked
in the opposite order from the one expected. Two assertions passed and two
remained unmet. This comparison covered two of the ten regions described in
the paper and used different scores. The broader claim remains open.

## What changed in the second PIANO iteration?

**23 and 25 December · Cycles 25 and 26 · [#323](https://github.com/difflabai/alz-perturb-gan/pull/323) · Partial after two iterations.**
The [PIANO record][piano] ends with an earlier summary that still describes
the second iteration as queued. Its dated results and the
[25 December follow-up](https://github.com/difflabai/alz-perturb-gan/pull/323#issuecomment-8077121775)
confirm that both iterations were recorded.

| Date | Recorded finding | Reported assertions |
| --- | --- | --- |
| 23 December | Both layer groups showed a decline in APP. The difference between groups did not establish the expected increase in layer 2. | 4 passed, 1 unmet |
| 25 December | Neither layer 2 supertype showed the expected increase. The MME finding in AnG did not replicate in LEC. The note makes no claim of a reversal. | 4 passed, 3 unmet |

Both iterations used regions other than the one in the paper, which was
unavailable locally.

[cosine]: https://github.com/difflabai/alz-perturb-gan/blob/7b4fccd6917246c964db2312aebabc961c6d1635/paper_watch/notes/seaad_cosine_disease_score.md
[pereda]: https://github.com/difflabai/alz-perturb-gan/blob/f2a9167494378822f9a9c4fae063192aade9f67b/paper_watch/notes/pereda_state_split.md
[pertscan]: https://github.com/difflabai/alz-perturb-gan/blob/8eb0a61d88631a334bf5c5340631532fe08aa918/paper_watch/notes/pertscan_gse289721.md
[besta]: https://github.com/difflabai/alz-perturb-gan/blob/727bb1c647006a41120b0cce2addc7c328e0a579/paper_watch/notes/besta_clustered_null.md
[macro]: https://github.com/difflabai/alz-perturb-gan/blob/d4a8b316fb8c92407346c3bba031914d99ea0483/paper_watch/notes/macro_context_audit.md
[dam]: https://github.com/difflabai/alz-perturb-gan/blob/9adf2cb842ec1e9acfefd4aeed7747f5d9b78200/paper_watch/notes/dam_population_shift.md
[piano]: https://github.com/difflabai/alz-perturb-gan/blob/388b571fa4121daf742fb02169ea4caeceecabbe/paper_watch/notes/piano_trajectory_audit.md
