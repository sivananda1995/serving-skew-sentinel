# ADR-003: exact Shapley over every subset, because the model is linear before the sigmoid

**Status:** accepted
**Measured by:** `experiments/attribution_agreement.py` → `docs/experiments/attribution.json`

## The question and the cheap answer

Once the tool knows the score moved, the next question is which feature moved it. The cheap answer is
one at a time: take the training vector, swap in one feature's serving value, rescore, and call the
difference that feature's contribution. One scoring pass per feature. It is what almost every parity
dashboard does.

It does not add up. The score is a sigmoid of a linear combination, so the effect of changing two
features together is not the sum of the effects of changing each alone. The numbers are individually
meaningful and collectively incoherent, and somebody triaging an incident reads them as a
decomposition of the gap, which they are not.

## Decision

Compute Shapley values **exactly**, over all `2**k` subsets of the differing features, and publish
both methods side by side with the amount the cheap one misses.

Exactness is affordable because of one structural fact. The logit of any hybrid vector is the training
logit plus the sum of the per-feature logit deltas of the features taken from serving:

```
logit(hybrid) = logit(training) + sum(delta_j for j in subset)
```

So each subset is one addition rather than one forward pass, and the whole enumeration is a handful of
array operations over the sampled rows. Sampling was never necessary at this size; it was only
necessary if the score had to be recomputed per subset.

The ceiling is `MAX_EXACT = 16` differing features, which is `2**16` subsets per row. Above it the
tool **refuses**, with an error naming the count, rather than silently switching to a sampled Shapley
and printing it under the same heading as an exact one. An approximation labelled as exact is worse
than no attribution: it is an attribution nobody will re-derive.

## What the disagreement measures out to

Across the **13 of 13** scenarios that produce a score gap at all:

* exact Shapley sums to the whole gap in every one of them, which is the definition and is asserted
  rather than assumed;
* the two methods name the same top feature in 12 of them;
* the worst relative additivity error is **142.7%**, meaning the one-at-a-time parts miss the whole by
  more than the whole;
* on `slot_swap` the cheap method gets the **sign of the entire gap backwards**: the exact
  decomposition sums to +0.019138 and the one-at-a-time parts sum to -0.008173.

That last one is the case worth stating plainly. Two feature slots are filled in the wrong order, so
`country_risk` receives what `device_score` should have and the reverse. Swapping either one alone
moves the score one way; swapping both moves it the other. A single-swap method cannot see an
interaction, and a slot swap is nothing but an interaction. The top feature it names is `device_score`
and the feature actually carrying the gap is `country_risk`.

## Consequences

* The report prints both columns and the difference, so a reader who has seen one-at-a-time numbers
  elsewhere can see where they came from and where they go wrong. Printing only the exact numbers
  would be defensible and would leave the reader unable to reconcile this tool with their dashboard.
* The disagreement is a published metric, not a footnote: `top_agrees` is in the payload and the
  markdown says "the two methods disagree about which feature matters most" when they do.
* The linear-logit shortcut is a property of this model class. A tree ensemble or a network needs a
  real forward pass per subset, and the `MAX_EXACT` ceiling would then have to come down to about ten
  features. The shortcut is documented at the point of use so that whoever swaps the model knows
  which assumption they are spending.
* `tests/test_attribute_and_drift.py` checks the shortcut against a full rescoring of every hybrid on
  a small case. A fast path with no slow path to check it against is a fast path nobody should trust.
