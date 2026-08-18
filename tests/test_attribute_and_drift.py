"""Attribution and drift.

The attribution tests pin the property that motivates the exact computation: Shapley values
sum to the whole score gap and the cheap one-at-a-time numbers do not. On a scenario where two
features interact, the cheap method here gets the sign of the whole incident backwards, and
that is asserted rather than described.

The drift tests pin the discriminator. A moved population with identical implementations must
read as drift and not as skew, because those two verdicts send an engineer to different files.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from skewsentinel import OnlineConfig, attribute, discriminate, measure_drift, psi, replay
from skewsentinel.attribute import MAX_EXACT, as_frame
from skewsentinel.drift import EPSILON, band, ks, split_by_time
from skewsentinel.errors import AttributionError


def paired(store, requests, spec, **kwargs):
    return replay(store, requests, spec, **kwargs)


# -------------------------------------------------------------------- attribution


def test_nothing_to_attribute_when_the_paths_agree(store, requests, spec, model):
    result = attribute(model, paired(store, requests, spec), sample=120)
    assert result.features == ()
    assert result.shapley == {}
    assert result.mean_total_delta == 0.0


def test_shapley_sums_to_the_whole_gap(store, requests, spec, model):
    result = attribute(
        model,
        paired(store, requests, spec, online_config=OnlineConfig(time_unit="milliseconds",
                                                                clip_amount_to=None)),
        sample=200,
    )
    assert result.shapley_sum == pytest.approx(result.mean_total_delta, abs=1e-12)


def test_one_at_a_time_does_not_sum_to_the_whole_gap_when_features_interact(store, requests,
                                                                          spec, model):
    """The reason the exact computation is worth its cost."""
    result = attribute(
        model,
        paired(store, requests, spec,
               online_config=OnlineConfig(swap_features=("country_risk", "device_score"))),
        sample=250,
    )
    assert result.additivity_error > abs(result.mean_total_delta), (
        "on this scenario the cheap method misses the total by more than the total"
    )
    assert (result.one_at_a_time_sum > 0) != (result.mean_total_delta > 0), (
        "and it gets the sign of the whole incident backwards"
    )
    assert not result.top_agrees, "and it names a different feature as the culprit"


def test_a_single_feature_skew_is_attributed_to_that_feature(store, requests, spec, model):
    result = attribute(
        model, paired(store, requests, spec,
                      online_config=OnlineConfig(time_unit="milliseconds")), sample=150)
    assert result.features == ("seconds_since_last_txn",)
    assert result.shapley_top == "seconds_since_last_txn"
    assert result.top_agrees
    assert result.additivity_error == pytest.approx(0.0, abs=1e-12)


def test_the_attribution_frame_is_ordered_by_the_exact_value(store, requests, spec, model):
    result = attribute(
        model,
        paired(store, requests, spec, online_config=OnlineConfig(time_unit="milliseconds",
                                                                null_sentinel=-999.0)),
        sample=150,
    )
    frame = as_frame(result)
    assert list(frame.columns) == ["feature", "shapley", "one_at_a_time", "difference"]
    magnitudes = frame["shapley"].abs().to_numpy()
    assert (np.diff(magnitudes) <= 1e-12).all()


def test_an_empty_replay_cannot_be_attributed(store, requests, spec, model):
    pair = paired(store, requests, spec)
    pair.offline = pair.offline.head(0)
    with pytest.raises(AttributionError, match="empty"):
        attribute(model, pair, sample=5)


def test_the_exact_ceiling_is_documented_and_enforced():
    assert MAX_EXACT == 16, "the ceiling is quoted in the docs, so it is pinned here"


# -------------------------------------------------------------------------- drift


def test_an_unmoved_population_is_stable():
    rng = np.random.default_rng(3)
    values = rng.normal(size=4000)
    index, detail = psi(values[:2000], values[2000:])
    assert index < 0.1
    assert band(index) == "stable"
    assert len(detail) >= 5


def test_a_shifted_population_is_reported_as_moved():
    rng = np.random.default_rng(3)
    reference = rng.normal(size=2000)
    current = rng.normal(loc=1.4, size=2000)
    index, _ = psi(reference, current)
    assert index > 0.25
    assert band(index) == "moved a lot"


def test_an_empty_bucket_is_floored_rather_than_dropped():
    """A category present in the reference and gone now is the most informative thing here."""
    reference = np.concatenate([np.zeros(500), np.ones(500)])
    current = np.zeros(500)
    index, detail = psi(reference, current, bins=4)
    assert index > 0
    assert any(entry["floored"] for entry in detail)
    assert all(entry["current_share"] >= EPSILON for entry in detail)


def test_too_little_data_reports_no_drift_rather_than_a_number():
    index, detail = psi(np.arange(4.0), np.arange(4.0), bins=10)
    assert index == 0.0
    assert detail == []


def test_ks_needs_data_and_otherwise_says_nothing():
    assert ks(np.arange(3.0), np.arange(3.0)) == (0.0, 1.0)
    statistic, pvalue = ks(np.random.default_rng(1).normal(size=500),
                           np.random.default_rng(2).normal(loc=2, size=500))
    assert statistic > 0.5 and pvalue < 0.01


def test_drift_is_measured_per_feature(store, requests, spec):
    pair = paired(store, requests, spec)
    reference, current = split_by_time(pair.online, spec.time_key)
    results = measure_drift(pair.online, spec.numeric, reference, current)
    assert {item.feature for item in results} == set(spec.numeric)
    assert all(item.reference_rows > 0 and item.current_rows > 0 for item in results)


def test_a_moved_world_is_drift_and_not_skew(store, requests, spec):
    """The verdict that decides whether somebody reads a pipeline or schedules a retrain."""
    moved = requests.copy()
    cut = np.quantile(moved["decision_ts"].to_numpy(), 0.5)
    late = moved["decision_ts"].to_numpy() >= cut
    moved.loc[late, "amount_minor"] = (moved.loc[late, "amount_minor"] * 2.4).astype(np.int64)

    pair = paired(store, moved, spec)
    from skewsentinel.compare import compare_features

    assert all(item.agrees for item in compare_features(pair)), "both paths must still agree"
    reference, current = split_by_time(pair.online, spec.time_key)
    drift = measure_drift(pair.online, ("amount_minor",), reference, current)
    assert drift[0].moved
    assert discriminate(False, True)["quadrant"] == "drift_only"


def test_every_quadrant_has_guidance():
    for skew in (False, True):
        for drift in (False, True):
            verdict = discriminate(skew, drift)
            assert verdict["guidance"]
            assert verdict["quadrant"]
    assert "retrain" in discriminate(True, True)["guidance"]


def test_the_split_is_a_time_split(store, requests, spec):
    pair = paired(store, requests, spec)
    reference, current = split_by_time(pair.online, spec.time_key)
    times = pair.online[spec.time_key].to_numpy()
    assert times[reference].max() <= times[current].min()
    assert reference.sum() + current.sum() == len(times)


def test_drift_serialises_with_its_epsilon(store, requests, spec):
    pair = paired(store, requests, spec)
    reference, current = split_by_time(pair.online, spec.time_key)
    payload = measure_drift(pair.online, ("amount_minor",), reference, current)[0].to_json()
    assert payload["epsilon"] == EPSILON
    assert "psi" in payload and "band" in payload
    assert isinstance(pd.Series([payload["psi"]]).iloc[0], float)
