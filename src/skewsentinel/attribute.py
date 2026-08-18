"""Which feature moved the score, computed two ways, with the disagreement published.

Once the tool knows the score moved, the next question is which feature moved it. The cheap answer
is
one at a time: swap one feature from the serving vector into the training vector, rescore, and call
the difference that feature's contribution. It costs one scoring pass per feature, it is what almost
every parity dashboard does, and it is wrong in a specific way that matters here.

It is wrong because the contributions do not add up. The model is a sigmoid of a linear score, so
the
effect of changing two features together is not the sum of the effects of changing each alone. Feed
one-at-a-time numbers to somebody triaging an incident and they will chase the feature with the
largest single-swap effect, which is not always the feature carrying the most of the actual gap.

Shapley values fix the additivity by construction: they are defined so that the parts sum exactly to
the whole, which here means `score(serving) - score(training)`. Exactly is the operative word. This
module computes them **exactly**, by enumerating every subset of the differing features, not by
sampling. That is affordable because of one structural fact about the model: the score is a monotone
transform of a *linear* combination, so the logit of any hybrid vector is the training logit plus
the
sum of the per-feature logit deltas for the features taken from serving. Every one of the 2**k
subsets
is then one addition rather than one forward pass, and the whole exact computation is a few array
operations.

The cost is the 2**k, so there is a hard ceiling: `MAX_EXACT` features. Above it the tool refuses
rather than silently switching to a sampled approximation and reporting it as exact.
`experiments/attribution_agreement.py` measures how far the cheap method drifts from the exact one
on
the real scenarios, and the answer is not "negligible".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

from .errors import AttributionError
from .model import Model
from .replay import Replay

#: 2**16 subsets times the sampled rows is the point where this stops being instant. Above it the
#: tool refuses; a sampled Shapley reported as exact would be worse than no attribution.
MAX_EXACT = 16


@dataclass
class Attribution:
    """Per-feature contribution to the score gap, by both methods."""

    features: tuple[str, ...] = ()
    shapley: dict[str, float] = field(default_factory=dict)
    one_at_a_time: dict[str, float] = field(default_factory=dict)
    rows: int = 0
    mean_total_delta: float = 0.0
    shapley_sum: float = 0.0
    one_at_a_time_sum: float = 0.0
    method: str = "exact"

    @property
    def shapley_top(self) -> str | None:
        return max(self.shapley, key=lambda name: abs(self.shapley[name])) if self.shapley else None

    @property
    def oat_top(self) -> str | None:
        if not self.one_at_a_time:
            return None
        return max(self.one_at_a_time, key=lambda name: abs(self.one_at_a_time[name]))

    @property
    def top_agrees(self) -> bool:
        return self.shapley_top == self.oat_top

    @property
    def additivity_error(self) -> float:
        """How much the one-at-a-time contributions miss the total by. Shapley's is zero."""
        return abs(self.one_at_a_time_sum - self.mean_total_delta)

    def to_json(self) -> dict:
        return {
            "features": list(self.features),
            "rows": self.rows,
            "method": self.method,
            "mean_total_delta": self.mean_total_delta,
            "shapley": {name: round(value, 8) for name, value in self.shapley.items()},
            "one_at_a_time": {name: round(value, 8)
                              for name, value in self.one_at_a_time.items()},
            "shapley_sum": self.shapley_sum,
            "one_at_a_time_sum": self.one_at_a_time_sum,
            "shapley_top": self.shapley_top,
            "one_at_a_time_top": self.oat_top,
            "top_agrees": self.top_agrees,
            "additivity_error": self.additivity_error,
        }


def _logit_deltas(model: Model, replay: Replay, rows: np.ndarray
                  ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The training logit, and the logit change contributed by each feature taken from serving.

    This is the shortcut the exact computation rests on. The design matrix is linear in the model's
    coefficients, so swapping a feature's columns from training to serving shifts the logit by a
    quantity that does not depend on which other features were swapped. Compute those shifts once
    and
    every hybrid vector's score is an addition.
    """
    offline_matrix, _ = model.design(replay.offline.iloc[rows])
    online_matrix, _ = model.design(replay.online.iloc[rows])
    base = offline_matrix @ model.coefficients + model.intercept

    column_index: dict[str, list[int]] = {}
    position = 0
    for feature in model.spec.features:
        width = 1 if feature.kind == "numeric" else len(feature.vocabulary)
        column_index[feature.name] = list(range(position, position + width))
        position += width

    deltas: dict[str, np.ndarray] = {}
    for name, columns in column_index.items():
        difference = online_matrix[:, columns] - offline_matrix[:, columns]
        deltas[name] = difference @ model.coefficients[columns]
    return base, deltas


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-value))


def attribute(model: Model, replay: Replay, *, sample: int = 300,
              seed: int = 20260818) -> Attribution:
    """Attribute the mean score gap to features, exactly, over a sample of requests."""
    total_rows = len(replay.offline)
    if total_rows == 0:
        raise AttributionError("nothing to attribute: the replay is empty")
    rng = np.random.default_rng(seed)
    rows = (np.sort(rng.choice(total_rows, size=sample, replace=False))
            if sample < total_rows else np.arange(total_rows))

    base, deltas = _logit_deltas(model, replay, rows)
    moving = tuple(name for name, delta in deltas.items() if np.any(delta != 0.0))
    result = Attribution(features=moving, rows=len(rows))

    shift = sum((deltas[name] for name in moving), start=np.zeros_like(base))
    online_total = _sigmoid(base + shift)
    result.mean_total_delta = float(np.mean(online_total - _sigmoid(base)))

    if not moving:
        return result
    if len(moving) > MAX_EXACT:
        raise AttributionError(
            f"{len(moving)} features moved, and an exact Shapley attribution enumerates "
            f"2**{len(moving)} subsets. The ceiling is {MAX_EXACT}. Narrow the comparison with "
            "--features, or accept the one-at-a-time numbers and read their additivity error, "
            "because a sampled Shapley reported as exact would be worse than no attribution."
        )

    # One at a time: the cheap method, and the one being audited.
    for name in moving:
        swapped = _sigmoid(base + deltas[name])
        result.one_at_a_time[name] = float(np.mean(swapped - _sigmoid(base)))
    result.one_at_a_time_sum = float(sum(result.one_at_a_time.values()))

    # Exact Shapley. v(S) is the mean score with the features in S taken from serving.
    count = len(moving)
    values: dict[frozenset, np.ndarray] = {}
    for size in range(count + 1):
        for subset in combinations(moving, size):
            shift = sum((deltas[name] for name in subset), start=np.zeros_like(base))
            values[frozenset(subset)] = _sigmoid(base + shift)

    weights = {
        size: factorial(size) * factorial(count - size - 1) / factorial(count)
        for size in range(count)
    }
    for name in moving:
        others = [other for other in moving if other != name]
        contribution = np.zeros_like(base)
        for size in range(count):
            for subset in combinations(others, size):
                key = frozenset(subset)
                contribution += weights[size] * (values[key | {name}] - values[key])
        result.shapley[name] = float(np.mean(contribution))
    result.shapley_sum = float(sum(result.shapley.values()))
    return result


def as_frame(attribution: Attribution) -> pd.DataFrame:
    """The two attributions side by side, ordered by the exact one."""
    rows = [
        {
            "feature": name,
            "shapley": attribution.shapley.get(name, 0.0),
            "one_at_a_time": attribution.one_at_a_time.get(name, 0.0),
            "difference": (attribution.one_at_a_time.get(name, 0.0)
                           - attribution.shapley.get(name, 0.0)),
        }
        for name in attribution.features
    ]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.reindex(frame["shapley"].abs().sort_values(ascending=False).index)
