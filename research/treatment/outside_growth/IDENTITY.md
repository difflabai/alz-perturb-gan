# Checks before joining the outcomes

16 December 2026. We have the sample metadata, exposure levels and predictions. We have not opened matched responses. This supplement to [METHODS.md](METHODS.md) records exclusions from the archived metadata.

* Require an explicit µM unit in `sample`. Exclude 2,047 neural or peripheral observations with a missing unit that would otherwise enter the identity check. Exclusions are assigned sequentially. No unit was inferred from the size of a number.
* In `spid_map`, the BioSeek sample TP0000073B05 for triclosan has low mapping confidence. Remove its 16 observations from the airway and immune checks. Absence of a mapping file entry is different from a low-confidence entry. Keep the sample ID and substance checks, and show the subset with an explicit analytical pass separately.
* The suffixed Tox21 sample codes have their own entry in the source mapping. The legacy table does not assert that they are identical vials. We do not transfer an analytical pass from an unsuffixed code. Conservatively exclude a suffix with the same substance if the unsuffixed code has a caution. When reporting repeat counts across Tox21 codes count the shared numeric stem only once. Summaries still group physical measurements by the source sample code.
* Keep each frozen top ten intact when readings are unavailable. Report how many could be checked. Neither an unavailable result nor a replacement choice earns credit. Do not change the planned gene measurements in response to a match.

The SQL gzip has SHA-256 `ee159e1cdd28996f85db13e742700d8d76ef9d5baf31e3b5e00d249899529c7b`. The coverage ledger, analysis code and predictions accompany this note. The file list in [PREDICTIONS.sha256](PREDICTIONS.sha256) fixes the inputs to prediction and the selected rankings. The original release commit also records the version of the outcome analysis written in advance.
