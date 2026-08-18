# Defending this project in an interview

Written for the person who built it, to be read the night before. Every number quoted here is in
`docs/metrics.json`, re-measured by `tools/collect_metrics.py`, and checked against this document by
`tools/check_numbers.py`. If a number in this file is wrong, CI fails, so quote them without hedging.

The thing to remember under pressure: this project is not "I built a parity checker". Parity checking
is the easy 20% and the interviewer knows it. The project is **three arguments about what a parity
checker cannot do**, each with a measurement attached.

---

## The thirty-second version

> Training and serving skew is two implementations of the same feature definition drifting apart
> quietly. A parity check finds the difference but cannot tell you which side is wrong, because
> neither side is a reference. So this implements the declared semantics a third time and arbitrates a
> sample against it. That turns 13 named causes out of 16 into 16 of 16, with a blamed side on 12. It
> costs about 20x the serving path on 200 sampled requests, and 10 arbitrated rows are enough to
> separate the two faults that parity cannot distinguish.

---

## The one-minute version, with the interesting part first

> The counter-intuitive result is that mismatch rate and damage are unrelated. One scenario differs on
> 90.2% of requests and changes one decision out of 1,200. Another differs on 9.2% and changes 106. So
> severity is measured in changed decisions at a declared threshold, not in differences, and a tool
> that ranks incidents by mismatch rate ranks those two exactly backwards.
>
> The second result is about attribution. Everybody attributes a score gap one feature at a time, and
> the parts do not add up because the score is a sigmoid of a linear combination. This computes exact
> Shapley over every subset, which is affordable because the logit of a hybrid vector is the training
> logit plus the per-feature logit deltas, so each subset is one addition instead of a forward pass.
> On a feature-slot swap the cheap method gets the sign of the whole gap backwards, and the worst
> relative additivity error across the matrix is 142.7%.
>
> The third is that skew and drift get the same dashboard and need opposite responses: skew wants a
> code change, drift may want a retrain, and retraining on a skewed training set makes the skew
> permanent. Both are computed and the quadrant is named with the action.

---

## Questions you should expect

### "Isn't this just a diff between two dataframes?"

The diff is one of nine modules. What a diff cannot do is name the cause, and naming the cause is what
turns a dashboard into a triage tool.

Concretely: a training window that reaches past the decision instant and a serving window that is too
short produce *identical* evidence under a diff. Same three features, same direction, similar
magnitude. One is a leak that inflates the offline metric and cannot be fixed at serving. The other is
a serving defect that currently costs 4 decisions out of 1,200. Different owner, different fix,
different urgency, and a diff cannot separate them. Run `sentinel audit --scenario time_travel_leak
--referee-sample 0` and you get three `unexplained_skew` findings, which is exactly what a diff would
give you.

### "Why implement the semantics a third time? That's three places to change."

Because the alternative is having no reference. Two implementations that disagree give a symmetric
statement, and the question is not symmetric.

The cost is real and I priced it: the referee takes about 0.24 s for 200 requests against the serving
path's 0.01 s, so **about 20x the serving path**, and it only ever runs on a sample. I quote that to
the nearest five because it is wall-clock and moves between machines. It is deliberately written to be obviously
correct rather than fast: a Python loop, one entity at a time, no vectorisation, no shared code with
either production path. A vectorised referee would share code and therefore share bugs with the path
it is judging, which defeats the entire purpose.

And yes, adding a semantic means editing three places. That is the price of being able to name a side,
it is paid once per semantic, and the test suite fails when one of the three is forgotten.

### "How do you know the referee is right?"

I do not, in the sense that matters: the referee implements the *declared* semantics, so it is right by
construction and wrong in practice if the declaration is wrong. That is why the spec is a reviewed file
next to the model rather than a dashboard setting, and why the arbitration output prints the agreement
rate for **every** feature rather than only the disagreeing ones. If the referee says both paths
deviate on a feature, the likely explanation is that the spec is wrong, and `blame()` returns
`neither` for exactly that case instead of picking a side.

### "10 arbitrated rows sounds too few. Isn't that overfitting to your fixture?"

It is a measurement on this fixture and I would not generalise it. What the sweep in
`experiments/referee_value.py` establishes is that the verdict is *stable* from 10 rows up, not that 10
is universally enough. The default is 200 because the report also prints per-feature agreement rates,
and a rate computed over ten rows reads as noise to a human even when the verdict it supports is
correct. If somebody asks me to defend a number here, the honest answer is "10 on this fixture, 200 by
default, and it is a flag".

### "Tolerance 1e-6 rather than exact equality. Isn't that letting bugs through?"

The opposite, and this is measurable. A serving runtime that casts to float32 is a *correct* serving
runtime, and under exact comparison the same correct platform is flagged on **98% of requests**. An
alert that fires on 98% of requests where nothing is wrong is muted within a week, and a muted alert
cannot catch the real thing either. Tolerance zero does not make the check stricter, it makes it absent
on a delay.

The sweep runs ten tolerances from 0 to 1e-1 against both a correct float32 platform and a real
`-999` sentinel bug. The workable band is 1e-07 to 0.1, seven orders of magnitude wide, and the bug is
caught at every tolerance in it including the widest. That band is wide because the two failure modes
differ by nine orders of magnitude, which is a fact about these features rather than a licence to set
tolerances loosely.

Two things I do not do: pick a tolerance for a feature that has not declared one, and convert units. A
feature declared in seconds and delivered in milliseconds is a finding, not something to normalise away
quietly.

### "What's the hardest bug you found while building it?"

The leak that cost nothing.

The first version of `experiments/leakage_cost.py` measured a time-travel leak worth 0.002 AUC, and the
sentence sitting in my draft was "leakage is overrated". It was wrong, and it was not a finding about
leakage. It was a finding about a synthetic world where the future window carried the same information
as the past one.

Real leakage is expensive because the future contains the *consequence of the label*: a card used
fraudulently gets used again, hard, within hours. So a window that reaches past the decision instant
does not merely see more events, it sees events the label caused, and a model fitted on it learns to
predict fraud from its own aftermath. Once `inject_consequences` put that in the world, the leaky
model's offline figure overstated what serving delivers by **0.0874 AUC**, 0.8853 on its own features
against 0.7979 on the same serving features, while being **0.0133 AUC worse** than the honest model in
production. Excellent offline, worse in production,
which is the entire shape of the problem.

The causal direction matters and is in the code: labels are drawn *before* the bursts are added,
because the label causes the burst. Drawing them from the post-burst features would have been its own
leak, and I would have measured that instead.

### "Tell me about a bug your tests didn't catch."

The fixture would not hold still, and the only reason anybody noticed was a drift assertion on the
control scenario.

The consequence bursts are injected after each fraudulent request, and requests start halfway through
the event window. So the first request's seven-day window contained no bursts and the last one's was
fed by two weeks of accumulated incidents. Every accumulating feature ramped across the stream,
`amount_sum_7d` reached a population stability index of **0.117** against a band of 0.10, and the tool
correctly reported drift on a world where nothing had moved. All 219 tests passed; the ramp was in the
data, not in the code.

The cheap fix was to raise the drift threshold until the control went quiet. That would have been the
wrong one, because the threshold is the thing under test and a fixture that cannot hold still cannot
demonstrate that a stable population reads as stable. So `inject_history` gives the incident process a
warm-up: each labelled fraud is mirrored by an earlier incident on a different entity, reproducing the
observed rate in the period the reference window reads from. The worst feature in the control is now
0.056.

The generalisable lesson: a synthetic fixture has a first day and production does not, and any
accumulating feature will ramp across that boundary. That is worth checking before publishing any
drift number measured on generated data.

### "Why exact Shapley? Isn't sampling standard?"

Sampling is standard because people assume the exponential is unavoidable. Here it is not, for a
structural reason: the score is a sigmoid of a linear combination, so the logit of any hybrid vector is
the training logit plus the sum of the per-feature logit deltas of the features taken from serving.
Each of the `2**k` subsets is one addition rather than one forward pass, so the whole exact
enumeration is a few array operations.

I would not claim this generalises. It is a property of this model class. A tree ensemble or a network
needs a real forward pass per subset and the ceiling would come down from 16 features to about ten,
which is why the shortcut is documented at the point of use rather than buried.

Above 16 differing features the tool **refuses** rather than switching to sampling and printing the
result under the same heading as an exact one. An approximation labelled exact is worse than no
attribution, because nobody will re-derive it.

### "Show me where the cheap method actually gets it wrong."

`slot_swap`: two feature slots filled in the wrong order, so `country_risk` receives what
`device_score` should have and vice versa. Swapping either alone moves the score one way; swapping both
moves it the other. Exact decomposition sums to +0.019138. One-at-a-time sums to -0.008173. The sign of
the whole gap is backwards, and the top feature it names is `device_score` when the feature actually
carrying the gap is `country_risk`.

A slot swap is nothing but an interaction, and a single-swap method cannot see an interaction. Across
the 13 scenarios with a gap the two methods agree on the top feature in 12, so this is one case in
thirteen, and it is the case with the second-largest AUC cost in the matrix.

### "Why does a window mismatch block when it only changes four decisions?"

Because severity is a judgement about two things and I print both: what the difference costs now, and
what kind of mistake produced it. A window declared as seven days and implemented as three is a wrong
implementation, and today's traffic mix is not a bound on tomorrow's.

The same reasoning runs the other way: `precision_loss` never blocks even when it shows up on 98% of
requests, because the spec said that difference was acceptable, so it is reported at severity
`expected`. Deriving severity from cost alone would mute a defect that is currently cheap. Deriving it
from the cause alone would page somebody about a rounding difference.

### "How do you know it detects what you say it detects?"

16 injected scenarios, each declaring the causes it expects, replayed through the real offline and
online implementations. The published matrix and the test suite run the **same code path**, which is
deliberate: a tool whose examples come from one harness and whose tests come from another has two
behaviours and the published one is the one nobody checks.

Three scenarios expect silence and get it. Two causes have no scenario, `unexplained_skew` and
`population_drift`, and the test asserts that those two **and no others** are missing, so a cause added
without an injector fails the build rather than becoming a claim with no evidence.

### "What can't it catch?"

Worth having ready, because the honest answer is more convincing than a claim of completeness.

* **A fault shared by both paths.** If the same wrong window length is implemented identically on both
  sides, parity is perfect and the referee catches it only because the *spec* disagrees. If the spec
  is also wrong, nothing here helps: three implementations of a wrong definition agree.
* **Anything below the declared tolerance.** By construction and by design, and the report states the
  tolerance next to every verdict so the reader knows what was permitted.
* **A skew that never crosses the threshold.** It is reported and does not block, and that is the
  intended behaviour, but if the threshold moves later the same skew becomes an incident nobody
  re-examined.
* **Row-level faults in the request stream itself.** This audits feature computation given a request,
  not whether the request was assembled correctly upstream of both paths.
* **Anything about labels.** Whether the model should be retrained is a question about performance
  against labels, and the drift half deliberately stops short of answering it.

### "Why synthetic data?"

Because the claims are about detection and cost, and both need ground truth. I know which fault was
injected, so "named as declared" is a checkable statement rather than an opinion; and I have labels, so
"0.2577 AUC" is a measurement. On real data neither is available and every number in the README becomes
an anecdote.

The cost of synthetic data is what I described above: fixtures have artefacts, and one of them fooled
me for a while. That is why the drift number and the leak number both have their own experiment and
their own write-up.

### "What would you do next?"

In order of value, not effort:

1. **Point it at two real pipelines.** The scenario registry lives outside the package precisely so it
   can be replaced, and the CLI imports it lazily so the boundary is visible. The work is a spec and an
   adapter, not a rewrite.
2. **Persist a baseline.** Today every run is standalone. A stored run would let the tool say "this
   feature started disagreeing at 14:20", which is usually the first question in an incident.
3. **Widen the referee to non-linear models**, which means giving up the linear-logit shortcut for
   attribution and lowering the exact ceiling. I would want to measure how much accuracy a sampled
   Shapley loses before agreeing to ship one.
4. **Sample the arbitration adaptively**: arbitrate more rows on the features that disagree and fewer
   on the ones that do not, which would let the default sample come down without losing the printed
   rates.

---

## Places the code contradicts an intuition, worth having ready

* **Strictest is not safest.** Tolerance zero flags a correct platform on 98% of requests.
* **A large difference can be harmless and a small one expensive.** 90.2% of requests differing changes
  one decision; 9.2% changes 106.
* **The two cost currencies disagree.** The costliest scenario by AUC is not the costliest by
  decisions, and the report carries both because either one alone triages the queue wrong.
* **Adding a third implementation makes the tool more trustworthy, not less.** More code, but the only
  code that can name a side.
* **Parity cannot see a shared upstream change and drift can.** Which is why the quadrant exists rather
  than a single verdict.
* **Refusing beats approximating.** The attribution refuses above 16 features rather than silently
  sampling, and the drift half says "not measured" rather than reporting zero.

---

## If they ask what you would change about your own design

Say these, in this order. Volunteering them reads as judgement rather than as weakness.

1. **The severity rules are hand-written.** Fourteen causes, each with a hand-tuned rule, and I know
   from experience that rule 15 breaks rule 4. The matrix is what keeps that honest, and it is a
   containment measure rather than a solution. A learned classifier over the evidence shape would be
   the interesting alternative and would need labelled incidents I do not have.
2. **`unexplained_skew` is a real outcome and I would like it to be rarer.** It currently only appears
   when arbitration is off, which is a good sign, but the fallback exists because I know the taxonomy
   is incomplete.
3. **The window-family detection absorbs stragglers.** When three window aggregates move together I
   emit one finding rather than three, and the absorption rule is a heuristic about correlated
   features. It is right on this fixture and I would want to see it against real pipelines before
   trusting it.
4. **One model class.** Everything about the attribution's affordability rests on logistic regression.
   I would rather have said "any model" and I cannot.
