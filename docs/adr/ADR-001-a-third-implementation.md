# ADR-001: parity cannot say which side is wrong, so the spec gets implemented a third time

**Status:** accepted
**Measured by:** `experiments/referee_value.py` → `docs/experiments/referee_value.json`

## The problem

A parity check compares two implementations on the same request and reports where they differ. That
is a symmetric statement, and the question an engineer actually has is not symmetric: *which one do I
fix?*

Two faults make the point. In one, the training pipeline computes a seven-day window that reaches
past the decision instant, so it has seen the future. In the other, the serving pipeline computes a
three-day window where seven was intended. In both cases the training values are larger than the
serving values on most requests, on the same three features, by a similar amount. Parity produces the
same evidence for both.

The first is a leak that inflates the offline metric and cannot be fixed by anything at serving. The
second is a serving defect that costs almost nothing today and will cost more when the traffic mix
changes. The remediation, the owner, and the urgency are all different, and no comparison of the two
paths against each other can tell them apart, because neither path is a reference.

## Decision

The spec declares the semantics: the window length, whether it is as-of, the clip, the fill value for
a missing device score, the value for a country outside the risk table, the unit of every feature.
`referee.py` implements those semantics a third time, directly and slowly, one request at a time,
with no vectorisation and no caching. For a sampled request it computes what the features *should* be
and reports which of the two production paths matches.

That gives a three-way verdict per feature: `training`, `serving`, `both`, or `neither`. `neither` is
the interesting one, because it means the two paths differ and both are wrong, which happens when a
shared upstream change lands.

## What it is worth, measured

| | causes named as declared | side blamed |
|---|---:|---:|
| without the referee | 13 of 16 | 0 |
| with the referee | 16 of 16 | 12 |

The three scenarios that only the referee names are `time_travel_leak`, `window_mismatch` and
`stale_features`: the whole window family. Without arbitration all three collapse to
`unexplained_skew` on three features each, which is a true statement and not a useful one.

Ten arbitrated rows are enough to separate the confusable pair. Not two hundred: **10 arbitrated
rows**, and the sweep in the experiment shows the verdict is stable from there up. The default is 200
because the sample also feeds the per-feature agreement rates that the report prints, and a rate over
10 rows reads as noise even when it is not.

## The cost, and why the design is deliberately slow

For the same 200 requests the batch path takes about 0.02 s, the serving path about 0.01 s, and the
referee about 0.24 s. That is **about 20x the serving path**, on a sample rather than on the whole
stream.

The multiple is quoted to the nearest five deliberately, and the experiment reports the minimum of
five repeats rather than a single shot. Both of those are the result of the first version publishing
21.6 and then 15.0 on two consecutive runs of the same idle machine: the serving path takes about ten
milliseconds for 200 requests, so a millisecond of scheduler noise moves it by 10% and moves the ratio
by a third. Best-of-five brought consecutive runs to 19.6 and 20.3, and the spread of each measurement
is reported next to it so the noise is visible instead of hidden. A receipt that cannot be reproduced
is not a receipt, so the prose claims the order of magnitude and the JSON carries the raw seconds.

The referee is written to be obviously correct rather than fast: a Python loop, one entity at a time,
each window recomputed from the event log with no shared state. A vectorised referee would share code
and therefore share bugs with the batch path it is supposed to judge, which defeats the point. It is
affordable because it never runs on more than a sample, and the sample is a flag.

## Consequences

* A referee that disagrees with the *spec's own author* is a possibility this design accepts: it
  implements the declared semantics, so it is right by definition and wrong in practice if the
  declaration is wrong. The spec is therefore reviewed like code and the arbitration rates are
  printed for every feature, not only for the ones that disagree.
* `--referee-sample 0` turns arbitration off, and the report then says "no arbitration was run, so no
  side is blamed" rather than leaving the reader to assume. A caveat that is not printed is a caveat
  nobody has.
* Adding a semantic to the spec means adding it to three implementations. That is the cost of being
  able to name a side, it is paid once per semantic, and `tests/test_compare_and_referee.py` fails
  when one of the three is forgotten.
