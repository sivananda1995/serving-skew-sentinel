"""The training pipeline: one batch job that builds the whole training set.

This is the path a Spark or SQL job takes. It sees every request at once, so it can aggregate with
vectorised window reads, and it has no latency budget to worry about. Everything it does is
configuration rather than hard-coded, because the interesting failures are configuration
disagreements with the serving path rather than logic errors inside either one.

The `as_of` switch is the important one. With it on, a window aggregate for a decision at instant T
covers ``[T - 7 days, T)``: strictly before T, because the transaction being scored is not evidence
about itself. With it off, the same aggregate covers ``[T - 7 days, T + 7 days)``, which is what
happens when somebody writes the aggregation as a plain group-by over the whole event table and
joins it on the entity. Every row still looks plausible. The offline metrics improve. The model
cannot possibly reproduce the feature at serving time, because half of it has not happened yet.

``experiments/leakage_cost.py`` measures what that costs, and the number is the reason this switch
exists rather than a paragraph about point-in-time correctness.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .store import DAY, Store

#: What ``seconds_since_last_txn`` is when the entity has no earlier event at all. A declared cap
#: rather than a NaN, because both paths have to agree about it and "missing" would make the feature
#: nullable for no benefit.
NO_HISTORY_SECONDS = 30 * DAY


@dataclass(frozen=True)
class OfflineConfig:
    """Everything the batch job decides that the serving path also has to decide."""

    window_days: int = 7
    #: True is point-in-time correct. False is the leak, and it is a switch rather than a bug so the
    #: cost of the leak can be measured against the same data.
    as_of: bool = True
    #: Winsorise the transaction amount before the model sees it. Real, and a classic skew when the
    #: serving path never learns about it.
    clip_amount_to: int | None = 25_000
    #: What the batch job substitutes when the upstream device score is missing.
    device_score_fill: float | None = 0.0
    #: What the batch job uses for a country the risk table has never seen.
    unknown_country_risk: float = 0.0

    def to_json(self) -> dict:
        return {
            "window_days": self.window_days,
            "as_of": self.as_of,
            "clip_amount_to": self.clip_amount_to,
            "device_score_fill": self.device_score_fill,
            "unknown_country_risk": self.unknown_country_risk,
        }


def build_training_frame(store: Store, requests: pd.DataFrame,
                         config: OfflineConfig | None = None) -> pd.DataFrame:
    """The training set: one row per request, the model's nine features, and the keys."""
    config = config or OfflineConfig()
    entity_ids = requests["entity_id"].to_numpy(dtype=np.int64)
    instants = requests["decision_ts"].to_numpy(dtype=np.int64)

    if config.as_of:
        aggregates = store.window(entity_ids, instants, config.window_days)
    else:
        # The leak: the window is centred on the decision instead of ending at it, so the aggregate
        # includes events that had not happened when the decision was made.
        ahead = instants + config.window_days * DAY
        aggregates = store.window(entity_ids, ahead, config.window_days * 2)

    # `seconds_since_last_txn` is computed from the honest reader in both branches, so the leaky
    # scenario isolates the three window aggregates. A production leak would corrupt this feature
    # too; keeping it clean here is what makes the attribution in the leak report readable.
    honest_last = store.window(entity_ids, instants, config.window_days)["last_ts"]
    since = np.where(honest_last >= 0, instants - honest_last, NO_HISTORY_SECONDS)

    amounts = requests["amount_minor"].to_numpy(dtype=np.int64)
    if config.clip_amount_to is not None:
        amounts = np.minimum(amounts, config.clip_amount_to)

    opened = np.array([store.account(int(entity))["opened_ts"] for entity in entity_ids],
                      dtype=np.int64)
    device = np.array(
        [
            store.account(int(entity))["device_score"]
            if store.account(int(entity))["device_score"] is not None
            else np.nan
            for entity in entity_ids
        ],
        dtype=np.float64,
    )
    if config.device_score_fill is not None:
        device = np.where(np.isnan(device), config.device_score_fill, device)

    risk = np.array(
        [
            store.risk_of(country) if store.risk_of(country) is not None
            else config.unknown_country_risk
            for country in requests["country"]
        ],
        dtype=np.float64,
    )

    return pd.DataFrame({
        "request_id": requests["request_id"].to_numpy(),
        "entity_id": entity_ids,
        "decision_ts": instants,
        "txn_count_7d": aggregates["count"].astype(np.float64),
        "amount_sum_7d": aggregates["sum"].astype(np.float64),
        "amount_max_7d": aggregates["max"].astype(np.float64),
        "seconds_since_last_txn": since.astype(np.float64),
        "amount_minor": amounts.astype(np.float64),
        "country_risk": risk,
        "account_age_days": np.maximum(0, (instants - opened) // DAY).astype(np.float64),
        "device_score": device,
        "merchant_category": requests["merchant_category"].to_numpy(),
    })
