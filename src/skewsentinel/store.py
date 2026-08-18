"""The world the two pipelines read from, and the requests they are both asked about.

A deliberately small fraud-scoring setup: an event log of card transactions, a country risk table,
an
account table with a nullable score
from an upstream service, and a list of scoring requests. Six
thousand events, twelve hundred requests, one fixed seed, and nothing reads the clock.

Two details in here carry weight.

**Time is integer epoch seconds everywhere.** Not a timezone-aware timestamp, not a pandas
`Timestamp`. The most common skew in production is a unit mismatch on a time delta, and modelling
time as an integer with a declared unit is what lets that bug be *injected* rather than described.
A datetime type would have quietly converted it away.

**The store exposes two different readers.** `window` is a vectorised batch reader over the whole
event log; `events_before` serves one entity at one instant. They exist separately because that is
how every real platform is built: a Spark or SQL job fills the training set, and a service with a
latency budget answers one request at a time. The interesting bugs live in the gap between those
two
implementations, so the tool cannot find them unless the gap is real here too.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .errors import StoreError

DAY = 86_400
SEED = 20260818

CATEGORIES = ("grocery", "fuel", "travel", "electronics", "gambling", "charity")
COUNTRIES = ("GB", "IE", "FR", "DE", "US", "NG", "RO")
# The risk table the model was trained against. `MT` shows up later in the request stream and is
# deliberately absent here, which is how an out-of-vocabulary lookup gets to happen for real.
COUNTRY_RISK = {"GB": 0.05, "IE": 0.07, "FR": 0.10, "DE": 0.09, "US": 0.22, "NG": 0.61,
                "RO": 0.44}
LATE_COUNTRY = "MT"


@dataclass
class Store:
    """An event log plus the dimension tables, with both readers on it."""

    events: pd.DataFrame
    accounts: pd.DataFrame
    country_risk: dict[str, float]

    def __post_init__(self) -> None:
        for column in ("entity_id", "event_ts", "amount_minor", "merchant_category", "country"):
            if column not in self.events.columns:
                raise StoreError(
                    f"the event log has no {column!r} column; it has "
                    f"{', '.join(self.events.columns)}"
                )
        if not self.events["event_ts"].is_monotonic_increasing:
            raise StoreError(
                "the event log is not sorted by event_ts. Both readers rely on the ordering, and "
                "an unsorted log would make the batch reader and the request reader disagree for "
                "reasons that have nothing to do with skew."
            )
        self._index = _EntityIndex(self.events)
        self._accounts = self.accounts.set_index("entity_id")

    # ------------------------------------------------------------- readers

    def window(self, entity_ids: np.ndarray, until: np.ndarray, days: int) -> dict[str, np.ndarray]:
        """Batch reader: aggregates for many (entity, instant) pairs at once.

        Half-open on both ends: events at or after ``until - days`` and strictly before ``until``.
        Strictly before matters. An event exactly at the decision instant is the transaction being
        scored, and counting it is a one-row time-travel leak.
        """
        return self._index.aggregate(entity_ids, until, days * DAY)

    def events_before(self, entity_id: int, instant: int, days: int) -> list[tuple[int, int]]:
        """Request reader: the (ts, amount) pairs one request would see, oldest first."""
        return self._index.slice_for(entity_id, instant, days * DAY)

    def last_event_before(self, entity_id: int, instant: int) -> int | None:
        return self._index.last_before(entity_id, instant)

    def account(self, entity_id: int) -> dict:
        try:
            row = self._accounts.loc[entity_id]
        except KeyError as exc:
            raise StoreError(f"no account row for entity {entity_id}") from exc
        return {"opened_ts": int(row["opened_ts"]),
                "device_score": None if pd.isna(row["device_score"])
                else float(row["device_score"])}

    def risk_of(self, country: str) -> float | None:
        """The trained risk for a country, or None when the country was never in the table."""
        return self.country_risk.get(country)

    def to_json(self) -> dict:
        return {
            "events": int(len(self.events)),
            "entities": int(self.events["entity_id"].nunique()),
            "first_event_ts": int(self.events["event_ts"].min()),
            "last_event_ts": int(self.events["event_ts"].max()),
            "countries_in_risk_table": sorted(self.country_risk),
        }


class _EntityIndex:
    """Per entity: the event timestamps and amounts, sorted, with prefix sums.

    The batch reader is a pair of `searchsorted` calls per request rather than a filter over the
    whole log, which keeps the replay in `replay.py` cheap enough that the experiments can run the
    entire matrix in one process.
    """

    def __init__(self, events: pd.DataFrame) -> None:
        self._by_entity: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        ordered = events.sort_values(["entity_id", "event_ts"], kind="stable")
        for entity_id, group in ordered.groupby("entity_id", sort=True):
            times = group["event_ts"].to_numpy(dtype=np.int64)
            amounts = group["amount_minor"].to_numpy(dtype=np.int64)
            prefix = np.concatenate([[0], np.cumsum(amounts)])
            self._by_entity[int(entity_id)] = (times, amounts, prefix)

    def _bounds(self, entity_id: int, until: int, seconds: int) -> tuple[np.ndarray, int, int]:
        times, _, _ = self._by_entity.get(entity_id, (np.empty(0, np.int64),) * 3)
        low = int(np.searchsorted(times, until - seconds, side="left"))
        high = int(np.searchsorted(times, until, side="left"))
        return times, low, high

    def aggregate(self, entity_ids: np.ndarray, until: np.ndarray,
                  seconds: int) -> dict[str, np.ndarray]:
        rows = len(entity_ids)
        count = np.zeros(rows, dtype=np.int64)
        total = np.zeros(rows, dtype=np.int64)
        largest = np.zeros(rows, dtype=np.int64)
        last = np.full(rows, -1, dtype=np.int64)
        for position in range(rows):
            entity_id = int(entity_ids[position])
            instant = int(until[position])
            times, low, high = self._bounds(entity_id, instant, seconds)
            if entity_id not in self._by_entity or high <= low:
                if entity_id in self._by_entity and high > 0:
                    last[position] = int(times[high - 1])
                continue
            _, amounts, prefix = self._by_entity[entity_id]
            count[position] = high - low
            total[position] = int(prefix[high] - prefix[low])
            largest[position] = int(amounts[low:high].max())
            last[position] = int(times[high - 1])
        return {"count": count, "sum": total, "max": largest, "last_ts": last}

    def slice_for(self, entity_id: int, instant: int, seconds: int) -> list[tuple[int, int]]:
        if entity_id not in self._by_entity:
            return []
        times, amounts, _ = self._by_entity[entity_id]
        low = int(np.searchsorted(times, instant - seconds, side="left"))
        high = int(np.searchsorted(times, instant, side="left"))
        return [(int(times[i]), int(amounts[i])) for i in range(low, high)]

    def last_before(self, entity_id: int, instant: int) -> int | None:
        if entity_id not in self._by_entity:
            return None
        times, _, _ = self._by_entity[entity_id]
        high = int(np.searchsorted(times, instant, side="left"))
        return int(times[high - 1]) if high > 0 else None


def build_world(entities: int = 400, days: int = 30, seed: int = SEED,
                requests: int = 1200) -> tuple[Store, pd.DataFrame]:
    """The store and the scoring requests, generated from a fixed seed.

    The label is a function of the features plus noise, so a model fitted on the honest training
    set
    genuinely learns something and a skewed serving vector genuinely costs accuracy. Without that,
    every impact number in the repository would be an artefact of a random label.
    """
    rng = random.Random(seed)
    start = 1_767_225_600  # 2026-01-01T00:00:00Z, written out so nothing reads the clock

    account_rows = []
    for entity_id in range(1, entities + 1):
        opened = start - rng.randint(30, 2200) * DAY
        # One account in nine has no device score. The upstream service is not always up, which
        # is
        # why `fill_value` exists in the spec and why the default-value skew is worth injecting.
        score = None if rng.random() < 0.11 else round(rng.betavariate(2, 5), 4)
        account_rows.append({"entity_id": entity_id, "opened_ts": opened, "device_score": score})
    accounts = pd.DataFrame(account_rows)

    event_rows = []
    for entity_id in range(1, entities + 1):
        # A heavy tail on activity, because a per-entity window aggregate behaves differently
        # for
        # an entity with 2 events and one with 60, and both must be right.
        activity = max(2, int(rng.paretovariate(1.6) * 9))
        for _ in range(min(activity, 70)):
            offset = rng.randint(0, days * DAY)
            amount = int(max(120, rng.lognormvariate(8.2, 1.1)))
            event_rows.append({
                "entity_id": entity_id,
                "event_ts": start + offset,
                "amount_minor": amount,
                "merchant_category": CATEGORIES[rng.randrange(len(CATEGORIES))],
                "country": COUNTRIES[rng.randrange(len(COUNTRIES))],
            })
    events = pd.DataFrame(event_rows).sort_values("event_ts", kind="stable").reset_index(drop=True)

    request_rows = []
    for index in range(requests):
        entity_id = rng.randint(1, entities)
        # Requests land in the second half of the window so most entities have some history.
        instant = start + rng.randint(days * DAY // 2, days * DAY)
        amount = int(max(150, rng.lognormvariate(8.4, 1.2)))
        # A country the risk table has never seen appears in the last fifth of the stream, which
        # is
        # how an out-of-vocabulary lookup happens without anyone editing a fixture.
        country = (LATE_COUNTRY if index > requests * 0.8 and rng.random() < 0.06
                   else COUNTRIES[rng.randrange(len(COUNTRIES))])
        request_rows.append({
            "request_id": index,
            "entity_id": entity_id,
            "decision_ts": instant,
            "amount_minor": amount,
            "merchant_category": CATEGORIES[rng.randrange(len(CATEGORIES))],
            "country": country,
        })
    scoring_requests = (pd.DataFrame(request_rows)
                        .sort_values("decision_ts", kind="stable")
                        .reset_index(drop=True))

    store = Store(events=events, accounts=accounts, country_risk=dict(COUNTRY_RISK))
    return store, scoring_requests


def inject_consequences(store: Store, requests: pd.DataFrame, labels: np.ndarray,
                        seed: int = SEED) -> Store:
    """After a fraudulent decision, the entity transacts heavily. Future-looking windows see it.

    This is the mechanism that makes a time-travel leak expensive rather than merely wrong, and
    without it the point of `experiments/leakage_cost.py` collapses. The first version of that
    experiment measured a leak worth 0.002 AUC and I nearly published that as "leakage is
    overrated". It was not a finding about leakage. It was a finding about a synthetic world where
    the future window carried the same information as the past one.

    Real leakage is expensive because the future contains the *consequence of the label*. A card
    that
    was used fraudulently gets used again, hard, within hours. So a window that reaches past the
    decision instant does not merely see more events, it sees events that the label caused, and
    a model
    fitted on it learns to predict fraud
    from its own aftermath. That model is excellent offline
    and
    worthless in production, and the size of that gap is the number the experiment exists to
    produce.

    Note the causal direction: the labels are drawn before the bursts are added, because the label
    causes the burst. Drawing them afterwards
    from the post-burst features would be its own leak.
    """
    rng = random.Random(seed + 7)
    extra: list[dict] = []
    for request, label in zip(requests.to_dict("records"), labels, strict=True):
        if not label:
            continue
        for _ in range(rng.randint(3, 9)):
            extra.append({
                "entity_id": int(request["entity_id"]),
                "event_ts": int(request["decision_ts"]) + rng.randint(600, 3 * DAY),
                "amount_minor": int(max(400, rng.lognormvariate(9.1, 0.9))),
                "merchant_category": CATEGORIES[rng.randrange(len(CATEGORIES))],
                "country": COUNTRIES[rng.randrange(len(COUNTRIES))],
            })
    if not extra:
        return store
    events = (pd.concat([store.events, pd.DataFrame(extra)], ignore_index=True)
              .sort_values("event_ts", kind="stable")
              .reset_index(drop=True))
    return Store(events=events, accounts=store.accounts, country_risk=dict(store.country_risk))


def inject_history(store: Store, requests: pd.DataFrame, labels: np.ndarray,
                   shift_days: int = 15, seed: int = SEED) -> Store:
    """The same burst process, replayed over the days before the request stream begins.

    This function exists because the control scenario failed a drift assertion, and the failure was
    real. `inject_consequences` only adds events *after* a scored request, and the requests start
    halfway through the event window, so the first request sees a 7 day window with no consequence
    bursts in it and the last one sees a window fed by two weeks of accumulated incidents. Every
    accumulating feature therefore ramps across the stream, `amount_sum_7d` reached a population
    stability index of 0.117 between the first and second halves, and the tool reported drift on a
    world where nothing had moved.

    That ramp is a property of where the fixture starts, not of the world it is meant to represent.
    Production has no first day. So the incident process is given a history: each labelled fraud is
    mirrored by an earlier incident on a different entity, which reproduces the observed rate and
    the observed temporal density in the period the reference window reads from.

    Keeping the artefact and relaxing the drift threshold instead would have been the cheaper fix
    and the wrong one: the threshold is the thing under test, and a fixture that cannot hold still
    cannot be used to demonstrate that a stable population reads as stable.
    """
    rng = random.Random(seed + 19)
    entities = store.accounts["entity_id"].to_numpy()
    shift = shift_days * DAY
    extra: list[dict] = []
    for request, label in zip(requests.to_dict("records"), labels, strict=True):
        if not label:
            continue
        instant = int(request["decision_ts"]) - shift
        entity_id = int(entities[rng.randrange(len(entities))])
        for _ in range(rng.randint(3, 9)):
            extra.append({
                "entity_id": entity_id,
                "event_ts": instant + rng.randint(600, 3 * DAY),
                "amount_minor": int(max(400, rng.lognormvariate(9.1, 0.9))),
                "merchant_category": CATEGORIES[rng.randrange(len(CATEGORIES))],
                "country": COUNTRIES[rng.randrange(len(COUNTRIES))],
            })
    if not extra:
        return store
    events = (pd.concat([store.events, pd.DataFrame(extra)], ignore_index=True)
              .sort_values("event_ts", kind="stable")
              .reset_index(drop=True))
    return Store(events=events, accounts=store.accounts, country_risk=dict(store.country_risk))


def label_requests(features: pd.DataFrame, seed: int = SEED) -> np.ndarray:
    """Ground truth, generated from the honest features so the model has something real to learn.

    Deliberately not a linear function of the model's own inputs: the interaction term is what makes
    one-at-a-time attribution disagree with Shapley in `experiments/attribution_agreement.py`, and
    that disagreement is one of the findings this repository publishes.
    """
    rng = np.random.default_rng(seed)
    logit = (
        -3.1
        + 2.4 * features["country_risk"].to_numpy()
        + 0.9 * np.log1p(features["amount_minor"].to_numpy() / 5000.0)
        + 0.7 * (features["txn_count_7d"].to_numpy() > 6).astype(float)
        - 1.3 * features["device_score"].to_numpy()
        - 0.0008 * np.minimum(features["account_age_days"].to_numpy(), 900)
        # The interaction: a big amount from a risky country is worse than either alone.
        + 1.6 * features["country_risk"].to_numpy()
        * np.log1p(features["amount_minor"].to_numpy() / 5000.0)
    )
    probability = 1.0 / (1.0 + np.exp(-logit))
    return (rng.random(len(probability)) < probability).astype(np.int64)


def write_parquet(frame: pd.DataFrame, path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return str(path)
