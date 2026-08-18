"""The two pipelines, and the property everything else depends on.

The load-bearing test in this file is the first one: with matched configuration, the batch
path and the serving path agree *exactly* on every feature of every request. Not within a
tolerance, exactly. If that ever stops being true, every injected skew becomes
indistinguishable from the two implementations having never been the same, and every
detection claim in the repository loses its meaning.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from skewsentinel import OfflineConfig, OnlineConfig, build_training_frame, serve
from skewsentinel.errors import ReplayError, StoreError
from skewsentinel.offline import NO_HISTORY_SECONDS
from skewsentinel.online import serve_many
from skewsentinel.replay import replay
from skewsentinel.store import DAY, Store, build_world


def served(store, requests, config=None) -> pd.DataFrame:
    return pd.DataFrame(serve_many(store, requests.to_dict("records"), config))


def test_the_two_paths_agree_exactly_when_the_configuration_matches(store, requests, spec):
    """The property the whole repository rests on."""
    batch = build_training_frame(store, requests, OfflineConfig())
    online = served(store, requests)
    for feature in spec.features:
        left = batch[feature.name].to_numpy()
        right = online[feature.name].to_numpy()
        if feature.kind == "categorical":
            assert (left.astype(str) == right.astype(str)).all(), feature.name
        else:
            differ = left.astype(float) != right.astype(float)
            assert not differ.any(), (
                f"{feature.name} differs on {int(differ.sum())} of {len(differ)} requests "
                "with matched configuration"
            )


def test_the_window_is_half_open_so_the_scored_transaction_is_not_evidence(store, requests):
    """An event exactly at the decision instant must not be counted: that is a one-row leak."""
    row = requests.iloc[0].to_dict()
    entity = int(row["entity_id"])
    instant = int(row["decision_ts"])
    events = store.events_before(entity, instant, 7)
    assert all(timestamp < instant for timestamp, _ in events)


def test_no_history_produces_the_declared_cap_on_both_sides(store, requests):
    batch = build_training_frame(store, requests, OfflineConfig())
    online = served(store, requests)
    capped = batch["seconds_since_last_txn"].to_numpy() == NO_HISTORY_SECONDS
    if capped.any():
        assert (online["seconds_since_last_txn"].to_numpy()[capped]
                == NO_HISTORY_SECONDS).all()


def test_the_leak_switch_makes_the_window_reach_past_the_decision(store, requests):
    honest = build_training_frame(store, requests, OfflineConfig(as_of=True))
    leaky = build_training_frame(store, requests, OfflineConfig(as_of=False))
    assert (leaky["txn_count_7d"] >= honest["txn_count_7d"]).all()
    assert leaky["txn_count_7d"].sum() > honest["txn_count_7d"].sum()


def test_every_online_knob_moves_something(store, requests):
    """A knob that changes nothing is a scenario that proves nothing."""
    baseline = served(store, requests)
    knobs = {
        "time_unit": OnlineConfig(time_unit="milliseconds"),
        "staleness_seconds": OnlineConfig(staleness_seconds=900),
        "clip_amount_to": OnlineConfig(clip_amount_to=None),
        "round_digits": OnlineConfig(round_digits=2),
        "unknown_country_risk": OnlineConfig(unknown_country_risk=0.22),
        "device_score_default": OnlineConfig(device_score_default=None),
        "null_sentinel": OnlineConfig(null_sentinel=-999.0),
        "window_days": OnlineConfig(window_days=5),
        "swap_features": OnlineConfig(swap_features=("country_risk", "device_score")),
        "dtype": OnlineConfig(dtype="float32"),
    }
    for name, config in knobs.items():
        current = served(store, requests, config)
        moved = any(
            not np.array_equal(baseline[column].to_numpy(), current[column].to_numpy())
            for column in baseline.columns if column != "merchant_category"
        )
        assert moved, f"the {name} knob changed nothing"


def test_staleness_slides_the_window_rather_than_truncating_it(store, requests):
    """A stale store moves *both* ends of the window, so the aggregate can go either way.

    I wrote this test asserting that a stale count is always lower, and it failed. A feature
    table materialised at T-900 holds the window [T-900-7d, T-900), so it has lost the newest
    events and gained one that was just outside the old lower bound. That is faithful to how a
    refreshed table behaves, and it is the reason the staleness rule in `diagnose.py` keys on
    the *share* of requests affected rather than on the direction of the difference: a
    one-sided rule would have missed half of them.
    """
    fresh = served(store, requests)
    stale = served(store, requests, OnlineConfig(staleness_seconds=900))
    difference = stale["txn_count_7d"].to_numpy() - fresh["txn_count_7d"].to_numpy()
    share = float((difference != 0).mean())
    assert 0 < share < 0.2, "a fifteen minute lag should touch a small share of requests"
    assert (difference < 0).any(), "some windows lose their newest event"
    assert np.abs(difference).max() <= 3, "a quarter hour cannot move a seven day count far"


def test_float32_moves_only_the_fractional_features(store, requests):
    exact = served(store, requests)
    narrow = served(store, requests, OnlineConfig(dtype="float32"))
    assert (exact["txn_count_7d"].to_numpy() == narrow["txn_count_7d"].to_numpy()).all()
    difference = np.abs(exact["country_risk"].to_numpy()
                        - narrow["country_risk"].to_numpy())
    assert 0 < difference.max() < 1e-6


def test_swapping_a_feature_the_path_does_not_produce_is_refused(store, requests):
    with pytest.raises(StoreError, match="does not produce"):
        serve(store, requests.iloc[0].to_dict(),
              OnlineConfig(swap_features=("country_risk", "nope")))


def test_an_impossible_online_config_is_refused():
    with pytest.raises(StoreError, match="time_unit"):
        OnlineConfig(time_unit="fortnights")
    with pytest.raises(StoreError, match="dtype"):
        OnlineConfig(dtype="float16")
    with pytest.raises(StoreError, match="staleness"):
        OnlineConfig(staleness_seconds=-1)


def test_an_unsorted_event_log_is_refused(store):
    shuffled = store.events.sort_values("amount_minor").reset_index(drop=True)
    with pytest.raises(StoreError, match="not sorted"):
        Store(events=shuffled, accounts=store.accounts, country_risk=store.country_risk)


def test_an_event_log_missing_a_column_names_it(store):
    trimmed = store.events.drop(columns=["country"])
    with pytest.raises(StoreError, match="country"):
        Store(events=trimmed, accounts=store.accounts, country_risk=store.country_risk)


def test_an_unknown_entity_is_reported(store):
    with pytest.raises(StoreError, match="no account row"):
        store.account(10_000_000)


def test_a_country_outside_the_risk_table_returns_none(store):
    assert store.risk_of("GB") is not None
    assert store.risk_of("MT") is None


def test_the_world_is_reproducible():
    first_store, first_requests = build_world(entities=40, days=10, requests=60)
    second_store, second_requests = build_world(entities=40, days=10, requests=60)
    assert first_store.events.equals(second_store.events)
    assert first_requests.equals(second_requests)


def test_a_different_seed_gives_a_different_world():
    left, _ = build_world(entities=40, days=10, requests=60, seed=1)
    right, _ = build_world(entities=40, days=10, requests=60, seed=2)
    assert not left.events.equals(right.events)


def test_the_request_stream_contains_a_country_the_table_never_saw(store, requests):
    unknown = [country for country in requests["country"].unique()
               if store.risk_of(country) is None]
    assert unknown, "the out-of-vocabulary scenario needs an unseen country to exist"


# ------------------------------------------------------------------------- replay


def test_a_replay_is_paired_row_for_row(store, requests, spec):
    paired = replay(store, requests, spec)
    assert paired.rows == len(requests)
    assert paired.offline["request_id"].equals(paired.online["request_id"])
    assert paired.offline[spec.entity_key].equals(paired.online[spec.entity_key])


def test_an_empty_replay_is_refused(store, spec, requests):
    with pytest.raises(ReplayError, match="proves nothing"):
        replay(store, requests.head(0), spec)


def test_a_request_frame_missing_a_key_is_refused(store, spec, requests):
    with pytest.raises(ReplayError, match="request_id"):
        replay(store, requests.drop(columns=["request_id"]), spec)


def test_the_replay_records_both_configurations(store, requests, spec):
    paired = replay(store, requests, spec,
                    online_config=OnlineConfig(time_unit="milliseconds"))
    payload = paired.to_json()
    assert payload["online_config"]["time_unit"] == "milliseconds"
    assert payload["offline_config"]["as_of"] is True
    assert payload["rows"] == len(requests)


def test_a_seven_day_window_is_seven_days(store, requests):
    """A window length bug would make every other test agree about the wrong thing."""
    row = requests.iloc[5].to_dict()
    entity, instant = int(row["entity_id"]), int(row["decision_ts"])
    inside = store.events_before(entity, instant, 7)
    assert all(instant - 7 * DAY <= timestamp < instant for timestamp, _ in inside)
