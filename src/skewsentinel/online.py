"""The serving path: one request at a time, written the way a service is written.

This is a second, independent implementation of the same nine features. It loops over the entity's
events rather than aggregating a column, it has no view of the other requests, and every decision
the
batch job made in configuration it has to make again. That duplication is the point. In every
platform I have seen, the training set is built by one system and the request is served by another,
and "the same feature" means "two teams read the same wiki page". The gap between the two
implementations is where training and serving skew lives, so a tool that hunts it needs the gap to
be
real rather than mocked.

The clean configuration agrees with the batch job exactly, feature for feature, on every request.
That property is tested, and it is what makes every injected difference attributable: when the
matched pair disagrees, it is because a knob was turned, not because the two implementations were
never the same to begin with.

Every field of `OnlineConfig` below is a skew somebody has actually shipped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .errors import StoreError
from .offline import NO_HISTORY_SECONDS
from .store import DAY, Store


@dataclass(frozen=True)
class OnlineConfig:
    """The serving path's half of the decisions, one skew per field."""

    window_days: int = 7
    #: The unit `seconds_since_last_txn` is reported in. The single most common skew in production,
    #: and the one that looks like a 1000x outlier rather than like a bug.
    time_unit: str = "seconds"
    #: What serving substitutes when the upstream device score is missing. `None` means it passes
    #: the missing value through, which is skew whenever the batch job filled it.
    device_score_default: float | None = 0.0
    #: How far behind the feature store is at request time. A materialised feature table refreshed
    #: every fifteen minutes is stale by up to fifteen minutes, and nobody writes that down.
    staleness_seconds: int = 0
    #: Whether serving applies the same winsorisation the batch job did.
    clip_amount_to: int | None = 25_000
    #: The precision the vector is assembled at. float32 is what a serving runtime does to save
    #: memory, and it is a real difference in the last bits.
    dtype: str = "float64"
    #: Rounding at the serialisation boundary. A feature that crosses a JSON API loses digits.
    round_digits: int | None = None
    #: What serving uses for a country the risk table has never seen. A sensible-looking default
    #: here, different from the batch job's, is a vocabulary skew.
    unknown_country_risk: float | None = 0.0
    #: A sentinel written in place of a missing value, instead of leaving it missing.
    null_sentinel: float | None = None
    #: Two feature slots the serving path fills in the wrong order. This is what happens when the
    #: vector is assembled positionally and a retrain reordered it: every value is individually
    #: valid, every feature is present, and the model reads one feature where it expects another.
    #: The most destructive skew in the repository and the hardest to see in a dashboard.
    swap_features: tuple[str, str] | None = None

    def __post_init__(self) -> None:
        if self.time_unit not in ("seconds", "milliseconds"):
            raise StoreError(f"time_unit {self.time_unit!r} must be seconds or milliseconds")
        if self.dtype not in ("float64", "float32"):
            raise StoreError(f"dtype {self.dtype!r} must be float64 or float32")
        if self.staleness_seconds < 0:
            raise StoreError("staleness_seconds cannot be negative")

    def to_json(self) -> dict:
        return {
            "window_days": self.window_days,
            "time_unit": self.time_unit,
            "device_score_default": self.device_score_default,
            "staleness_seconds": self.staleness_seconds,
            "clip_amount_to": self.clip_amount_to,
            "dtype": self.dtype,
            "round_digits": self.round_digits,
            "unknown_country_risk": self.unknown_country_risk,
            "null_sentinel": self.null_sentinel,
            "swap_features": list(self.swap_features) if self.swap_features else None,
        }


def serve(store: Store, request: dict[str, Any],
          config: OnlineConfig | None = None) -> dict[str, Any]:
    """The nine features for one request, computed the way the service computes them."""
    config = config or OnlineConfig()
    entity_id = int(request["entity_id"])
    instant = int(request["decision_ts"])
    # A stale store cannot see the most recent events. The request instant is unchanged, which is
    # exactly the asymmetry that makes staleness hard to spot: the timestamps look right.
    visible_until = instant - config.staleness_seconds

    window = store.events_before(entity_id, visible_until, config.window_days)
    count = 0
    total = 0
    largest = 0
    for _, amount in window:
        count += 1
        total += amount
        largest = max(largest, amount)

    last = store.last_event_before(entity_id, visible_until)
    since = (instant - last) if last is not None else NO_HISTORY_SECONDS
    if config.time_unit == "milliseconds":
        since = since * 1000

    amount = int(request["amount_minor"])
    if config.clip_amount_to is not None:
        amount = min(amount, config.clip_amount_to)

    account = store.account(entity_id)
    device = account["device_score"]
    if device is None:
        if config.null_sentinel is not None:
            device = config.null_sentinel
        elif config.device_score_default is not None:
            device = config.device_score_default
        else:
            device = None

    risk = store.risk_of(str(request["country"]))
    if risk is None:
        risk = config.unknown_country_risk

    age_days = max(0, (instant - account["opened_ts"]) // DAY)

    features: dict[str, Any] = {
        "txn_count_7d": float(count),
        "amount_sum_7d": float(total),
        "amount_max_7d": float(largest),
        "seconds_since_last_txn": float(since),
        "amount_minor": float(amount),
        "country_risk": None if risk is None else float(risk),
        "account_age_days": float(age_days),
        "device_score": None if device is None else float(device),
        "merchant_category": str(request["merchant_category"]),
    }

    if config.round_digits is not None:
        features = {
            name: (round(value, config.round_digits) if isinstance(value, float) else value)
            for name, value in features.items()
        }
    if config.swap_features is not None:
        left, right = config.swap_features
        missing = [name for name in (left, right) if name not in features]
        if missing:
            raise StoreError(
                f"cannot swap {left!r} and {right!r}: this path does not produce "
                f"{', '.join(missing)}"
            )
        features[left], features[right] = features[right], features[left]

    if config.dtype == "float32":
        import numpy as np

        features = {
            name: (float(np.float32(value)) if isinstance(value, float) else value)
            for name, value in features.items()
        }
    return features


def serve_many(store: Store, requests, config: OnlineConfig | None = None) -> list[dict[str, Any]]:
    """Replay a batch of requests through the serving path, one at a time.

    Deliberately a loop over `serve`. Vectorising it here would quietly turn the serving path into a
    second batch job and destroy the only thing this module is for.
    """
    config = config or OnlineConfig()
    return [serve(store, row, config) for row in requests]
