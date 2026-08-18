# ADR-002: skew and drift get the same dashboard and need opposite responses

**Status:** accepted
**Measured by:** `experiments/skew_matrix.py` → `docs/experiments/skew_matrix.json`

## The confusion this exists to remove

Both look identical on a feature dashboard: a distribution that is not where it was. They are not the
same problem and the responses are close to opposite.

| | skew | drift |
|---|---|---|
| comparison | **paired**: same entity, same instant, two implementations | **unpaired**: one implementation, two time windows |
| what changed | the code | the world |
| the fix | change the pipeline | possibly retrain, possibly nothing |
| retraining | makes it permanent | is the remedy, if labels say so |

Reporting drift as skew sends an engineer to debug a feature job that is working. Reporting skew as
drift schedules a retrain that fits the model to the bug and makes it undiagnosable afterwards,
because the training set now agrees with the broken serving path.

## Decision

Compute both, always, and report the quadrant rather than a single number.

* Skew: per-feature paired comparison against the declared tolerance, on identical inputs.
* Drift: population stability index between two windows of the *serving* vectors, quantile bins fitted
  to the reference window, empty buckets floored rather than dropped.

Then name the cell and say what to do in it. All four cells appear in the fixture and the verdict is
right in **16 of 16 scenarios**, which is the assertion that keeps this honest rather than decorative.

The uncomfortable cell is `both`, and it is uncomfortable in production too: a shared upstream change
can move both paths *together*, which a drift monitor sees and a parity check cannot. That is exactly
the case where a parity-only tool reports "no change" during a real incident, so neither signal alone
is enough and the tool refuses to pick one.

## Two statistical defaults that are usually wrong

**Bins come from the reference window, by quantile.** Equal-width bins on a skewed feature put almost
everything in one bucket and the index goes numb. Bins fitted to the current window instead of the
reference make consecutive runs incomparable, which is worse than numb because it looks fine.

**Empty buckets are floored, not dropped.** A category that was present in the reference and is absent
now is the most informative thing a drift measure can find. Dividing by its zero share gives infinity,
so implementations drop it and lose the finding. The floor keeps it, and the floor value is in the
payload so any large index driven by one empty bucket can be recognised as such.

## The mistake this ADR was written after

The control scenario failed a drift assertion, and the failure was real. The fixture injects
post-decision transaction bursts after each fraudulent request, so that a leaked future window has
something expensive to see. Requests start halfway through the event window, so the first request's
seven-day window contained no bursts and the last one's was fed by two weeks of accumulated
incidents. Every accumulating feature ramped across the stream, `amount_sum_7d` reached a population
stability index of **0.117**, and the tool correctly reported drift on a world where nothing had
moved.

The ramp was a property of where the fixture started, not of the world it represents. Production has
no first day. So `inject_history` gives the incident process a warm-up: each labelled fraud is
mirrored by an earlier incident on a different entity, which reproduces the observed rate in the
period the reference window reads from. `amount_sum_7d` now sits at 0.030 and the worst feature in
the control is 0.056, against a band of 0.10.

The cheaper fix was to raise the drift threshold until the control went quiet. That would have been
the wrong one: the threshold is the thing under test, and a fixture that cannot hold still cannot
demonstrate that a stable population reads as stable.

## Consequences

* Every audit computes both halves unless `--no-drift` is passed, and the report says which were
  measured. A quadrant verdict with one axis missing is not a quadrant verdict.
* The drift half is measured on the serving vectors, not on the training ones, because serving is
  where the population arrives.
* `population_drift` is a finding produced by the drift half rather than by the cause classifier, so
  it is one of the two causes with no scenario that produces it through parity, and
  `tests/test_scenarios.py` asserts exactly that rather than leaving the gap unexplained.
