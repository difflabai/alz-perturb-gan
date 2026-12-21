# Which comparisons are actually possible?

The [trial review](other_trials/review.csv) and [training list](other_trials/training.csv) are fixed before fitting. [Queries](other_trials/query.csv) contain only the easier measurement plus identifiers. The additional outcomes and some preliminary contrasts were already known. These are retrospective data from separate studies.

* Use the same preselected contrasts even when the easier measurement favors the second treatment. Score an exact tie as a tie and retain it in the absolute error. The direct choice count excludes comparisons to placebo and uses the registry contrast, not an assertion of superiority. In the score, compare different parents as ordered pairs. Other contrasts for the same parent share one weight, including comparisons between doses. Keep each trial and the comparison type in the table.
* The primary test uses the entire eligible training set. Also repeat the complete test after dropping the single unreliable small trial identified in the [earlier review](LINKED_REVIEW.md), if that trial remains. This is a diagnostic. No test-set exclusion follows from it. Preserve all other weights and settings. Report the number of distinct treatment groups contributing scores. A tiny training or test set is a limitation even if the model fits well.

In Alzheimer’s, two rivastigmine comparisons and two aducanumab comparisons each count as one group for error. There are only four groups, so this check can diagnose errors but cannot meet the minimum for advancement.
