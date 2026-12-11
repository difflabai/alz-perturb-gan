# Pereda Serras et al. glial-state split — readout conversion (Cycle 20)

Source: Pereda Serras, Chun, Espinoza, Almonte-Loya, Khan, Tang,
Oskotsky, Sirota, Condello, bioRxiv 2026-12-07 (posted 2026-12-09),
doi 10.64898/2026.12.07.772054 (preprint, CC-BY-ND).
Read level: abstract in full via OpenAlex 2026-12-11. bioRxiv full
text was Cloudflare-blocked this cycle (browser.open 403; live
browser Turnstile looped through 5+ challenges across two browser
environments) — the paper's own state gene lists and data
availability statement were NOT read. Access: UNVERIFIED.

Paper (as reported in the abstract): integrated three DLPFC
snRNA-seq datasets, 4.2M nuclei, 583 donors, 16 cortical cell
types; AD pathology and sex each associated with widespread,
largely concordant changes. Microglia and OPCs: two states each.
Both microglial states expanded in AD — a lipid-processing
DAM-like state, and a complement-high state retaining homeostatic
genes, already expanded in Intermediate AD and more abundant in
females regardless of stage. OPCs: AD expanded a
differentiation-braked state; a second state depleted in
Intermediate AD; female donors showed the same OPC shift. APOE4
changed NO glial state's abundance but shifted inflammatory /
interferon programs, most strongly in microglia. Authors' reading:
sex influences state abundance; APOE4 changes programs within
states.

Route: NEW TARGET + READOUT discipline. Abundance (composition)
and program (within-state distribution) are separate channels,
driven by different variables — a readout that pools them (every
donor-mean deviation score this watch runs) can attribute a sex
effect to disease or miss an APOE4 effect entirely. Standing
practice adopted: future readouts report the abundance channel
and the within-state program channel separately, split by sex
and APOE4 dose where donor metadata allow.

## Iteration 1 — 2026-12-11 (outline replication, local SEA-AD LEC)
Script: scripts/c20_pereda_state_split.py. Two anndata-backed
attempts OOM-killed on this host; shipped version streams the
CSR matrix via h5py (peak-light, ~67 s). Compartment: ABC
"Immune" subclass, LEC (11,791 cells, 34 donors with >=25 cells,
sex and APOE on file: 22 F / 12 M). Proxy programs (canonical
markers, NOT the paper's lists): lipid/DAM (APOE, LPL, SPP1,
TREM2, TYROBP, CST7); complement-high homeostatic (C1QA/B/C,
P2RY12, CX3CR1, TMEM119); interferon (IFIT3, IFIT1, ISG15,
USP18, IRF7, OAS1) — all 18 genes present. Complement share =
fraction of a donor's Immune cells with complement score >
lipid score. Results (notes/c20_pereda_results.json):
- H1 female-minus-male complement share: -0.009
  (Mann-Whitney one-sided p 0.88; permutation p 0.73) — NULL,
  point estimate opposite the paper's direction.
- H2 share vs ADNC Spearman -0.34; lipid score vs ADNC -0.11 —
  opposite / null vs the paper's expansion-with-AD.
- H3 APOE4 dose vs share -0.08 (paper: no abundance effect —
  the one consistent sign); APOE4 vs interferon score -0.08
  (paper: program shift — NOT seen here).
Verdict: HONEST NEGATIVE at toy scale, iteration 1 of 10.
Caveats that bound it: LEC is not DLPFC; "Immune" merges
microglia + PVM (cycle 13's SORL1 compartment warning); proxy
programs are not the paper's state calls; argmax share is
crude; n=34 donors. This does not refute the paper — it says
the split does not reproduce in this compartment with these
proxies. Named lever for iteration 2 (one change): microglia-
only compartment with the paper's actual state gene lists,
once the full text is reachable. PR: not opened — the local
clone still has no git remote configured (cycle 19 gate,
unchanged); files are in the local repo ready to push.
