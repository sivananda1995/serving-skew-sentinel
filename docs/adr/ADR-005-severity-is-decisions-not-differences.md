# ADR-005: severity is measured in changed decisions, and the two currencies disagree

**Status:** accepted
**Measured by:** `experiments/skew_matrix.py` → `docs/experiments/skew_matrix.json`

## What a difference count does not tell you

"`seconds_since_last_txn` differs on 100% of requests" is a true sentence that answers no question
anybody has at 3am. The questions are whether anything came out differently and whether to page
someone, and a mismatch rate cannot answer either, because the relationship between how often two
values differ and how much damage that does is not monotone in either direction.

Both directions occur in the fixture, on real injections rather than contrived ones:

| scenario | requests differing | decisions changed | severity |
|---|---:|---:|---|
| `json_rounding` | 90.2% | 1 (0.08%) | warning |
| `sentinel_999` | 9.2% | 106 (8.8%) | blocking |

The first is a value rounded to four decimals crossing a JSON boundary: almost every request differs,
and the differences are far below the width of a decision. The second is a `-999` written where a
missing value should be: one request in eleven is affected, and the model reads it as a real and
extreme observation, so the score moves hard and the decision follows.

A tool that ranks by mismatch rate ranks these exactly backwards.

## Decision

Every finding carries a severity, and severity is decided from the decision-level impact at the
declared operating point, not from the difference count:

* **blocking** (exit 1): decisions change, or the cause is a wrong implementation whose current flip
  count does not bound its future one.
* **warning** (exit 1 only under `--fail-on warning`): the two paths disagree in a way that is real
  and currently harmless.
* **expected** (never fails): the difference is inside what the spec permits, reported so that "no
  findings" continues to mean "nothing was found" rather than "nothing was looked for".

The impact block carries flips, flips up, flips down, the flip rate, the mean, 95th percentile and
maximum absolute score gap, and the AUC on both feature sets when labels are supplied. All of it at
one threshold, declared in the spec (see `ADR-004` for why it is declared rather than recalibrated).

## The two cost currencies disagree, and the report carries both

AUC gap answers "how much worse is this model". Flip rate answers "how many decisions came out
differently". They do not rank the scenarios the same way:

* the costliest scenario by AUC is `unit_seconds_ms`, at **0.2577 AUC**;
* the costliest by decisions is `sentinel_999`, which is an order of magnitude cheaper on AUC at
  0.0495;
* `slot_swap` changes **8.8% of decisions**, 105 decisions of 1,200, and costs 0.2296 AUC, so it
  is near the top on both.

A tool that triaged by one number alone would put the sentinel bug near the bottom of the queue on one
reading and near the top on the other. `tests/test_scenarios.py` asserts the disagreement, so the
claim fails loudly if a future change makes the two agree.

## Where severity is a judgement about the cause rather than the damage

`window_mismatch` blocks on 4 changed decisions out of 1,200. That looks harsh and is deliberate: a
window declared as seven days and implemented as three is a wrong implementation, and today's traffic
mix is not a bound on tomorrow's. The same reasoning runs the other way for `precision_loss`, which
never blocks even when it appears on 98% of requests, because the spec said that difference was
acceptable.

So severity is a function of two things, and the report prints both: what the difference costs now, and
what kind of mistake produced it. Deriving it from the cost alone would mute a defect that is currently
cheap. Deriving it from the cause alone would page somebody about a rounding difference.

## Consequences

* Exit codes are part of the interface and are tested through the installed command, three times per
  case, in `tests/test_exit_codes.py`. 0 nothing blocking, 1 a blocking finding, 2 a bad invocation,
  3 a side could not be built. A gate that cannot tell "the model is being fed the wrong features"
  from "the tool is broken" is a gate somebody switches off.
* `--fail-on` chooses the gate, because a team that has just switched this on wants blocking findings
  only and a team with a clean baseline wants warnings too. Both are reasonable and neither should
  require reading the source. The choice changes the exit code and never the output.
* A finding whose confidence is not high says so in every renderer, with the reason. A confident
  verdict that was a guess is the failure mode that retires a real incident.
