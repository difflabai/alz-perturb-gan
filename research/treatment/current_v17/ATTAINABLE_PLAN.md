# Could any choice of weights put this compound in the first five?

21 December 2026. We already know the [screen outcomes](ITERATION.md), the [earlier diagnostic](CHOICE.md), and how a four-dimensional retry behaved. This is a retrospective upper bound. It cannot select drugs, measure treatment benefit, or confer credit on an optimizer. A pass means a compound met the existing laboratory definition in this disease. An unclear result stays unclear.

## Hold the data fixed

Use each full training fold's 16 original [components](COMPONENT.md), training-only ranks and family-held candidate sets. No new measurements, model fits, labels or tie rules. Verify the inputs, order, overlap and previous individual dominance counts. Take the complete set of held candidates in each fold. Check what could have reached the first five under *any* nonnegative weights that sum to one, even allowing separate hindsight weights for each candidate. Include the previously identified subset in the original search. Keep that definition, verified market status and present treatment relevance distinct. Freeze reachability without using outcomes, then join the recorded grades, names and selected lists.

## Test each candidate

* Construct integer rank numerators using counts below and at each training threshold. Neutral stays zero. Divide by the training counts, exactly as in the original model. Use rational arithmetic or integer cross multiplication to check every witness and exclusion. Ignore machine rounding at genuine ties and prefer the earlier held row at equality.
* A positive certificate is a single nonnegative weight vector that places **at most four** rivals ahead. Report its rank and whether the cutoff needs tie breaking. A rule that needs hindsight or extremely precise weights is still attainable.
* A negative certificate requires a proof. Five rivals individually better in all features are enough. A stronger test uses groups of rivals. If a nonnegative combination of rival-minus-target rows is strictly positive on every feature, at least one of those rivals has to rank ahead. For nonnegative but weak inequalities, require the corresponding earlier-row tie guarantee. Five disjoint groups suffice. To cover overlapping groups branch on each possible rival ahead and repeat with that row removed until the four available places are exhausted. Store the certificates so they can be verified independently without the optimizer. Linear programming is only a way to find candidate proofs. If a proof is incomplete, mark the case open.
* Verify a finite suite of small designed cases, include ties and conflicts between features, check earlier choices and show the previous and stronger bounds separately. Compare available, excluded and open counts for all candidates, actual passes, unclear results and the original previously identified subset. A separate weight vector for each target overstates what a single rule can achieve. A certificate of possibility does not show that any learning method can recover it. A verified exclusion does not apply to signed weights or to new information.

## Decision

If no choice of weights could bring a known pass to the front, look for a missing measurement or a different representation before repeating the optimizer. If some could, examine which inputs and list positions were involved. Keep any retrospective recovery separate from prospective performance. The existing untreated comparison, reproducibility and safety requirements still apply.
