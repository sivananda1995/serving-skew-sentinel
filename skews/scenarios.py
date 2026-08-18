"""Fifteen ways training and serving stop agreeing, each one injected for real.

Every scenario here is a *configuration difference between two implementations*, which is what
training
and serving skew actually is. Nobody writes a bug called "unit mismatch"; somebody writes a serving
path that reports milliseconds because the upstream API does, while the batch job reports seconds
because the warehouse column is in seconds. Both are locally reasonable. So the injectors turn
exactly
one knob on one side and leave everything else alone, which is also what makes the detection claims
attributable: when the matched pair disagrees, it is because of the knob.

Three of the fifteen must not produce a blocking finding, and they are the ones that keep the tool
honest.

* `clean` is the control. A parity checker that cannot stay silent on a correct platform is a
checker
  that gets muted, and this is the row of the matrix that catches a rule which fires on everything.
* `float32_serving` is a real difference of about 3e-8 in a score, absorbed by the feature's
declared
  tolerance. Correct output: nothing.
* `population_drift` moves the world without touching either implementation. Both paths agree
exactly.
  A tool that reports this as skew sends somebody to debug a pipeline that is working.

And one pair is deliberately the same injection under two specs. `float32_serving` and
`float32_zero_tolerance` are the identical serving runtime, judged once with a sane tolerance and
once
with the tolerance set to zero. One reports nothing and one reports on almost every request. Which
is
correct depends entirely on what the platform promised, and putting both in the matrix is the
clearest
way to say that the tool applies a decision rather than making one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from skewsentinel.model import Model, train
from skewsentinel.offline import OfflineConfig, build_training_frame
from skewsentinel.online import OnlineConfig
from skewsentinel.spec import FeatureSpec, ModelSpec
from skewsentinel.store import (
    Store,
    build_world,
    inject_consequences,
    inject_history,
    label_requests,
)

SPEC_PATH = "specs/fraud.yaml"


@dataclass(frozen=True)
class Scenario:
    """One injected skew, and what the tool is expected to say about it."""

    slug: str
    title: str
    story: str
    #: The cause slugs `diagnose` should name. Empty means the correct output is silence.
    expected: tuple[str, ...]
    offline: OfflineConfig = field(default_factory=OfflineConfig)
    online: OnlineConfig = field(default_factory=OnlineConfig)
    #: Transform the request stream. Used only by the drift scenario, which moves the world
    #rather
    #: than either implementation.
    requests: Callable[[pd.DataFrame], pd.DataFrame] | None = None
    #: Per-feature tolerance overrides, for the pair of scenarios that differ only in the spec.
    tolerances: dict[str, float] = field(default_factory=dict)
    expect_drift: bool = False

    def spec_for(self, spec: ModelSpec) -> ModelSpec:
        if not self.tolerances:
            return spec
        features = tuple(
            replace(feature, tolerance=self.tolerances.get(feature.name, feature.tolerance))
            for feature in spec.features
        )
        return replace(spec, features=features)


def _move_the_population(requests: pd.DataFrame) -> pd.DataFrame:
    """Later requests carry larger amounts. Neither pipeline changes; the world does."""
    moved = requests.copy()
    cut = np.quantile(moved["decision_ts"].to_numpy(), 0.5)
    late = moved["decision_ts"].to_numpy() >= cut
    moved.loc[late, "amount_minor"] = (moved.loc[late, "amount_minor"] * 2.4).astype(np.int64)
    return moved


def _introduce_a_new_merchant_category(requests: pd.DataFrame) -> pd.DataFrame:
    """A merchant category the vocabulary has never seen, on the last tenth of the stream.

    Both implementations read the same column and pass the same string through, so parity is exact
    and a parity-only check reports nothing. The model still cannot represent the value: whatever
    the encoder does with it is a decision nobody made. This is the one cause in the matrix that is
    found while the two paths agree, which is why it exists as a scenario rather than a unit test.
    """
    renamed = requests.copy()
    cut = np.quantile(renamed["decision_ts"].to_numpy(), 0.9)
    late = renamed["decision_ts"].to_numpy() >= cut
    renamed.loc[late, "merchant_category"] = "crypto"
    return renamed


SCENARIOS: dict[str, Scenario] = {
    scenario.slug: scenario
    for scenario in (
        Scenario(
            "clean", "no skew (control)",
            "Both implementations agree on every feature of every request. The tool must say "
            "nothing.",
            expected=(),
        ),
        Scenario(
            "unit_seconds_ms", "seconds against milliseconds",
            "The serving path reports a time delta in milliseconds because the upstream API "
            "does. The most common skew in production and the one that looks like an outlier.",
            expected=("unit_mismatch",),
            online=OnlineConfig(time_unit="milliseconds"),
        ),
        Scenario(
            "time_travel_leak", "the training set saw the future",
            "The batch aggregation was written as a group-by over the whole event table, so a "
            "window for a decision at T includes events after T. Offline metrics improve and "
            "serving cannot reproduce them.",
            expected=("time_travel_leak",),
            offline=OfflineConfig(as_of=False),
        ),
        Scenario(
            "short_window", "the serving window is shorter",
            "Five days at serving where the spec says seven. Paired evidence looks exactly like "
            "the leak above; only the referee separates them.",
            expected=("window_mismatch",),
            online=OnlineConfig(window_days=5),
        ),
        Scenario(
            "stale_store", "the serving store is fifteen minutes behind",
            "A materialised feature table refreshed every quarter hour. Serving is right about "
            "most requests and wrong about the ones with a very recent event.",
            expected=("stale_features",),
            online=OnlineConfig(staleness_seconds=900),
        ),
        Scenario(
            "missing_passthrough", "the fill value is applied on one side only",
            "The batch job fills a missing device score with zero and the serving path passes "
            "the gap through, so the model server imputes it silently with something else.",
            expected=("default_value_mismatch",),
            online=OnlineConfig(device_score_default=None),
        ),
        Scenario(
            "sentinel_999", "a sentinel instead of a missing value",
            "Serving writes -999 where the score is unknown. The model reads it as a real and "
            "extreme observation, so the score moves hard in one direction.",
            expected=("sentinel_value",),
            online=OnlineConfig(null_sentinel=-999.0),
        ),
        Scenario(
            "clip_missing", "the winsorisation is applied on one side only",
            "The batch job caps the amount at 25,000 and serving does not, so the largest and "
            "most interesting transactions are the ones the model sees differently.",
            expected=("transform_missing",),
            online=OnlineConfig(clip_amount_to=None),
        ),
        Scenario(
            "unknown_country_default", "two defaults for one failed lookup",
            "A country outside the risk table scores zero in training and the table's average at "
            "serving, because two people picked a sensible default independently.",
            expected=("lookup_default_mismatch",),
            online=OnlineConfig(unknown_country_risk=0.22),
        ),
        Scenario(
            "json_rounding", "rounded crossing a serialisation boundary",
            "The feature crosses a JSON API that emits two decimal places. Differs on almost "
            "every request and changes no decision.",
            expected=("rounding_at_boundary",),
            online=OnlineConfig(round_digits=2),
        ),
        Scenario(
            "slot_swap", "two feature slots filled in the wrong order",
            "Serving assembles the vector positionally and a retrain reordered it. Every value "
            "is valid, every feature is present, and the model reads one feature where it "
            "expects another. The most destructive skew here and the hardest to see in a "
            "dashboard.",
            expected=("feature_slot_swap",),
            online=OnlineConfig(swap_features=("country_risk", "device_score")),
        ),
        Scenario(
            "float32_serving", "float32 in the serving runtime",
            "A real difference of about 3e-8 in a score, absorbed by the feature's declared "
            "tolerance. The correct output is silence.",
            expected=(),
            online=OnlineConfig(dtype="float32"),
        ),
        Scenario(
            "float32_zero_tolerance", "the same float32, judged with no tolerance",
            "One injection, two specs. With the tolerance set to zero the same correct platform "
            "reports on almost every request. Which reading is right is a question about what "
            "was promised, not about the data.",
            expected=("precision_loss",),
            online=OnlineConfig(dtype="float32"),
            tolerances={"country_risk": 0.0, "device_score": 0.0},
        ),
        Scenario(
            "new_merchant_category", "a category the vocabulary has never seen",
            "The last tenth of the stream carries a merchant category that was not in training. "
            "Both paths agree about it exactly, so a parity check is silent, and the model still "
            "has no coefficient for it.",
            expected=("unseen_category",),
            requests=_introduce_a_new_merchant_category,
        ),
        Scenario(
            "population_drift", "the world moved and both paths agree",
            "Later requests carry much larger amounts. Neither implementation changed, so parity "
            "is exact. A tool that calls this skew sends somebody to debug a working pipeline.",
            expected=(),
            requests=_move_the_population,
            expect_drift=True,
        ),
        Scenario(
            "drift_and_skew", "the world moved and the paths disagree",
            "Both at once, which is the uncomfortable case: the parity defect has to be fixed "
            "first, because retraining on a skewed training set makes the skew permanent.",
            expected=("unit_mismatch",),
            online=OnlineConfig(time_unit="milliseconds"),
            requests=_move_the_population,
            expect_drift=True,
        ),
    )
}


def world(seed: int = 20260818) -> tuple[Store, pd.DataFrame]:
    """The store every scenario reads, including the consequences of the labels.

    Built in five steps, and the order is the whole point. The event log comes first; a template
    label draw places a history of earlier incidents, so the incident process is already running
    when the request stream starts; the honest features are computed from that world; the real
    labels are drawn from those features; and only then are the post-decision bursts added,
    because a fraudulent decision causes further activity rather than the other way round.

    A window that ends at the decision instant cannot see those bursts and a window that reaches
    past it can, which is what gives `experiments/leakage_cost.py` something real to measure.
    """
    base, requests = build_world(seed=seed)
    # A first label draw, used only as a rate template for the incident history. `inject_history`
    # needs to know how often incidents happen and when, and that is what a label draw says. See
    # its docstring for why the history has to exist at all: without it the accumulating features
    # ramp across the request stream and the control scenario reports population drift.
    template = label_requests(build_training_frame(base, requests, OfflineConfig()), seed=seed)
    seeded = inject_history(base, requests, template, seed=seed)
    # The real labels are drawn from the world that includes that history, so nothing downstream
    # sees features the labels were not drawn from.
    honest = build_training_frame(seeded, requests, OfflineConfig())
    labels = label_requests(honest, seed=seed)
    return inject_consequences(seeded, requests, labels, seed=seed), requests


def fit_model(store: Store, requests: pd.DataFrame, spec: ModelSpec
              ) -> tuple[Model, np.ndarray, pd.DataFrame]:
    """Fit on the honest training set. Every scenario is judged against this one model.

    Deliberately one model for the whole matrix. Refitting per scenario would let the model absorb
    the
    injected skew, and the question being asked is what the skew does to *the deployed model*, not
    whether a model could have been fitted to the broken features.
    """
    honest = build_training_frame(store, requests, OfflineConfig())
    # The labels are regenerated from the honest features of the final store, which differ from
    # the
    # pre-burst ones only for later requests by the same entity. That drift is real signal
    # rather than
    # a leak: a fraudster's earlier activity genuinely does predict the next decision.
    labels = label_requests(honest)
    return train(honest, labels, spec), labels, honest


def build_case(slug: str, store: Store, requests: pd.DataFrame, spec: ModelSpec
               ) -> tuple[Scenario, pd.DataFrame, ModelSpec]:
    """The scenario, the request stream it wants, and the spec it wants to be judged under.

    `store` is accepted and unused on purpose: a scenario that mutated the store rather than the
    request stream would need it, and keeping the signature stable means adding one later is not a
    change to every caller.
    """
    del store
    if slug not in SCENARIOS:
        raise KeyError(f"unknown scenario {slug!r}; known: {', '.join(sorted(SCENARIOS))}")
    scenario = SCENARIOS[slug]
    stream = scenario.requests(requests) if scenario.requests else requests
    return scenario, stream, scenario.spec_for(spec)


def default_spec() -> ModelSpec:
    return ModelSpec.load(SPEC_PATH)


def all_features() -> tuple[FeatureSpec, ...]:
    return default_spec().features
