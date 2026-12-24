# What the registry search covers

The [plan](PLAN.md) was committed before retrieving new outcomes. We searched four condition terms using the API's synonym handling and required randomized allocation, an interventional study and posted results. We kept the original registry ID even where several conditions found the same study. The [snapshot](tables/version.json) was dated 22 December 2026. The searches included 531, 183, 814 and 228 records, respectively. Their union contained **1,661 studies**, including 1,226 with a drug, supplement or biological product intervention.

A title search flags possible daily activities or dementia, exacerbation or fracture measures. Of 354 flagged product trials, 79 named at least one intervention from the fixed list and 275 did not. There were 122 product studies with a match in a primary outcome title. The [counts](tables/denominator.csv), [flags](tables/screen.csv) and [record fingerprints](tables/registry.csv) document the screening pool. This is an aid to finding trials. It is not a census of direct efficacy tests. For example, 25,871 is the size of the VITAL recruitment cohort, not the number of people with COPD in its lung analysis.

## How to interpret the screen

* A broad word like dementia can refer to an assessment score in people who already have the condition. COPD queries can identify asthma and some vitamin D matches refer to background treatment. A named medicine may be present in both arms. One registration can have multiple publications. Searching titles can miss outcomes described only in a table, document or adverse event.
* The [name list](screen.py) includes selected brands and spelling variants. We kept the four query denominators unchanged. We hand-checked selected records against their design, formulations, comparators, endpoints, follow-up and adverse events. All 79 matches to a name and endpoint have a recorded disposition. We have not adjudicated all findings outside that set. The clinical notes name the included trials and account for their limitations. This is a targeted review, not a systematic meta-analysis.
* Trials outside the screen can be especially relevant for prevention, fracture events in trials of blood pressure treatment and older treatments that were already marketed before registration became commonplace. They do not inflate these denominators.

## Additional controls after screening

Exploratory additions on inspection of the primary outcome titles. Include the large **Ginkgo biloba** dementia-prevention trial (its reported hazard-ratio interval was already visible), **theophylline** alone or with prednisone in COPD, and the two phase 3 **dupilumab** trials and **denosumab** fracture trial as higher-priced positive controls where the registered endpoint fits. These choices are not evidence of an algorithm finding a new use. They test whether a general screen can surface patient-important results across a wide price range. They do not alter the [advancement rule](PLAN.md).

## What happened to the 79 records?

The [review log](panel.csv) assigns each registration to one category. Seventeen contributed data in the first pass. After seeing those outcomes we added ten comparisons to check how well the findings carried to different settings, doses and comparators. One more trial shares a pooled result with one of the ten. We kept that result once. The remaining 51 raised a different question or lacked a direct comparison in scope. We give the main reason for each, including timing, indication, background therapy and alternative comparators. Being left out says nothing about the effect of those medicines.

The ten additions cover serum monitoring in dementia, four comparisons of zoledronic acid and five respiratory comparisons including vitamin D. The [mapping](groups.tsv) and [outcomes](tables/records.csv) include 42 index registrations overall. This includes further hand-selected comparisons outside the 79. Some lack a title hit, some are outside the search terms, and others are exploratory controls. There are fewer independent experiments than rows. For example, the VITAL fracture report and its lung substudy involve the same recruitment cohort. The 42 exclude trials for which only a report or label supplied the data.

We chose these sensitivity checks after inspecting results. The numbers are descriptive and selection limits generalization. We have not counted registry records as votes or searched for a cutoff that changes the [decision rule](PLAN.md).
