# Can we reuse lab results filed under a different name?

**We kept one complete comparison for belinostat.** It fell short. We couldn’t add any new comparisons by matching names. Of 193 medicines, ten fell short and 183 still need data. No medicine passed both checks.

The files we downloaded lost some marks that describe a molecule’s shape. We recovered the original notation for **14 medicines** in older records. That let us keep 124 lab profiles, including the evidence for the completed comparison above.

[Look up a medicine](https://difflabai.github.io/alz-perturb-gan/#medicines) · [Decisions now](current.csv) · [Before and after](adjustments.csv) · [Reproduce](REPLAY.md)

## What changed for Alzheimer’s?

We set aside the disputed records for ranitidine and nizatidine. Ranitidine also has one matching record, but at the same concentration as a disputed one. We won’t reuse that average. Neither drug had a pair in range. We also flagged one extra sirolimus well. It wasn’t part of the published result.

[The E form](https://pubchem.ncbi.nlm.nih.gov/compound/3001055) and [the Z form](https://pubchem.ncbi.nlm.nih.gov/compound/657345) of ranitidine have distinct structure codes. [Measurements in solution](https://doi.org/10.1002/mrc.1260250305) show that they can interconvert. The mismatch is in the records. It cannot establish that different chemicals reached cells. We have no direct measurement tying the exact preparation in those experiments to the blood reference. The [earlier decisions](../exposure_gaps/current.csv) show what happens if we accept the old match.

## What would a shortcut add?

| How we match records | Extra levels | Within the lower blood estimate | New pairs in range |
| --- | ---: | ---: | ---: |
| Same name | 6 | 0 | 0 |
| Any name, synonym or similar structure | 14 | 0 | 0 |
| Verified new matches | 0 | 0 | 0 |

None of the extra readings would give us a new pair in range, even under the looser rules. A pair means two measurements at least twofold apart for the same medicine in the same test. A pair can still miss the gene target. [Every apparent gain](false_coverage.csv) · [Which IDs conflicted](identity_checks.csv)

## Why check the clinical trials too?

A catalogue listed bicalutamide as another name for talazoparib. [They are distinct drugs](https://www.cancer.gov/about-cancer/treatment/drugs/prostate). We blocked aliases that also name another parent drug in the catalogue. This project had no affected matches. **The same 308 study–medicine links reached review.** No outcome or safety comparison changed. [Names we held out](collisions.csv) · [Search before and after](after_names.csv)

The models still have the same frozen scores. This audit changes which observations we can count as comparable. It adds no new participants and shows no treatment benefit.
