# ADR-004: the tolerance is declared per feature, and zero is not the safe choice

**Status:** accepted
**Measured by:** `experiments/tolerance_cost.py` → `docs/experiments/tolerance_cost.json`

## The instinct this contradicts

A parity checker should be strict, and strictest means exact equality, so tolerance zero is the safe
default and anything else is a compromise somebody talked you into. That is the instinct, and it is
wrong in a way that can be measured rather than argued about.

A serving runtime that casts to float32 is a correct serving runtime. It is what an ONNX graph, a Go
service reading a float column, and most feature-store clients actually do. Under exact comparison the
same correct platform is reported as differing on **98% of requests**.

An alert that fires on 98% of requests on a system where nothing is wrong gets muted within a week,
and once it is muted it cannot catch the real thing either. Tolerance zero does not make the check
stricter. It makes the check absent, on a delay.

## Decision

Every feature declares its own tolerance in the spec, and the tool applies it rather than choosing it.
There is no global default, because the right value is a property of the quantity:

| feature | tolerance | why |
|---|---:|---|
| `amount_minor`, `amount_sum_7d` | 0 | integer pence; a difference of one is a real difference |
| `txn_count_7d`, `account_age_days` | 0 | counts and whole days; the same argument |
| `seconds_since_last_txn` | 1.0 | two clocks in two systems will not agree more closely than a second, and demanding it produces a nightly alert |
| `country_risk`, `device_score` | 1e-6 | floats crossing a service boundary; absorbs float32 and nothing that means anything |

## The sweep

Ten tolerances from 0 to 1e-1, each run against a correct-but-float32 platform and against a real bug
(a `-999` sentinel written in place of a missing device score):

| tolerance | correct platform | the real bug |
|---:|---|---|
| 0 | flagged on 98.2% of requests | caught, 106 decisions |
| 1e-9 | flagged on 80.8% | caught, 106 decisions |
| 1e-8 | flagged on 22.4% | caught, 106 decisions |
| 1e-7 to 1e-1 | silent | caught, 106 decisions |

So the workable band is **1e-07 to 0.1**, seven orders of magnitude wide, and the bug is caught at
every tolerance swept including the widest. The choice is not a trade-off between sensitivity and noise
in the region that matters; it is a choice between a working check and a muted one.

The band is wide *for this feature*. It is wide because a float32 round trip perturbs a score in the
seventh decimal and a sentinel perturbs it by a thousand. Two failure modes that differ by nine orders
of magnitude are easy to separate, and that is a fact about these features rather than a general
licence to set tolerances loosely.

## What the tool refuses to do

* It does not pick a tolerance for a feature that has not declared one: the spec's default is zero and
  the report states the tolerance next to every verdict, so a feature nobody thought about reads as a
  feature nobody thought about.
* It does not hide a difference that falls inside the tolerance. `float32_serving` and
  `float32_zero_tolerance` are the same injection judged under two specs, and the same tool reports
  silence for one and `precision_loss` for the other, at severity `expected` rather than `warning`,
  because a difference the spec permits is not a defect.
* It does not convert units. A feature declared in seconds and delivered in milliseconds is a finding,
  not something to normalise away. Silently rescaling to make a comparison pass is how a unit mismatch
  reaches production in the first place.

## Consequences

* The tolerance column is in every renderer. A verdict of "agrees" without the tolerance it agreed
  within is not a verdict.
* Changing a tolerance is a change to a reviewed file, with a diff, next to the feature's declared
  unit and description. That is the point of putting it in the spec rather than in a dashboard
  setting.
* `experiments/tolerance_cost.py` re-runs the whole sweep in CI, so the claim above stops being true
  out loud if either the platform simulation or the bug changes shape.
