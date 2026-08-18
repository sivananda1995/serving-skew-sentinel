"""Parity, impact, and the arbitration that names the guilty side.

The referee tests are the ones worth reading. Two scenarios in this repository produce
identical paired evidence and opposite fixes, and the only thing that separates them is a
third implementation of the declared semantics. These tests pin that: the leak is blamed on
training, the short window on serving, and a correct platform is blamed on nobody.
"""

from __future__ import annotations

import numpy as np
import pytest

from skewsentinel import OfflineConfig, OnlineConfig, arbitrate, blame, replay
from skewsentinel.compare import KNOWN_RATIOS, compare_features, measure_impact, unit_clashes
from skewsentinel.referee import arbitrate_one


def paired(store, requests, spec, **kwargs):
    return replay(store, requests, spec, **kwargs)


def parity_of(store, requests, spec, **kwargs):
    return {item.feature: item for item in compare_features(paired(store, requests, spec,
                                                                   **kwargs))}


# ------------------------------------------------------------------------ parity


def test_a_matched_replay_reports_no_mismatches(store, requests, spec):
    for parity in parity_of(store, requests, spec).values():
        assert parity.agrees, parity.feature
        assert parity.mismatch_rate == 0.0
        assert parity.examples == []


def test_a_unit_mismatch_is_a_constant_ratio_with_a_name(store, requests, spec):
    parity = parity_of(store, requests, spec,
                       online_config=OnlineConfig(time_unit="milliseconds"))
    entry = parity["seconds_since_last_txn"]
    assert entry.mismatch_rate == 1.0
    assert entry.ratio_is_constant
    assert entry.median_ratio == pytest.approx(1000.0, rel=1e-6)
    assert entry.ratio_name == KNOWN_RATIOS[1000.0]


def test_a_noisy_difference_is_not_reported_as_a_constant_ratio(store, requests, spec):
    parity = parity_of(store, requests, spec, offline_config=OfflineConfig(as_of=False))
    entry = parity["amount_sum_7d"]
    assert entry.mismatch_rate > 0.5
    assert not entry.ratio_is_constant
    assert entry.ratio_name is None


def test_the_leak_is_one_sided_and_the_signature_is_recorded(store, requests, spec):
    parity = parity_of(store, requests, spec, offline_config=OfflineConfig(as_of=False))
    entry = parity["txn_count_7d"]
    assert entry.online_lower_share == 1.0, "serving can never exceed a future-looking window"


def test_a_value_missing_on_one_side_counts_as_a_mismatch(store, requests, spec):
    parity = parity_of(store, requests, spec,
                       online_config=OnlineConfig(device_score_default=None))
    entry = parity["device_score"]
    assert entry.online_missing > 0
    assert entry.offline_missing == 0
    assert entry.mismatches == entry.online_missing


def test_an_unseen_category_is_counted_even_when_both_paths_agree(store, requests, spec):
    parity = parity_of(store, requests, spec)
    entry = parity["merchant_category"]
    assert entry.agrees
    assert entry.new_categories == ()


def test_unit_clashes_only_report_a_named_constant_ratio(store, requests, spec):
    parities = compare_features(paired(store, requests, spec,
                                       online_config=OnlineConfig(time_unit="milliseconds")))
    clashes = unit_clashes(parities, spec)
    assert [clash["feature"] for clash in clashes] == ["seconds_since_last_txn"]
    assert clashes[0]["reads_as"] == KNOWN_RATIOS[1000.0]
    quiet = unit_clashes(compare_features(paired(store, requests, spec)), spec)
    assert quiet == []


# ------------------------------------------------------------------------ impact


def test_a_matched_replay_changes_no_decisions(store, requests, spec, model, labels):
    impact = measure_impact(model, paired(store, requests, spec), labels)
    assert impact.flips == 0
    assert impact.mean_abs_delta == 0.0
    assert impact.offline_auc == impact.online_auc
    assert impact.auc_gap == 0.0
    assert impact.worst == []


def test_a_skew_that_moves_the_score_reports_flips_in_both_directions(store, requests, spec,
                                                                     model, labels):
    impact = measure_impact(
        model,
        paired(store, requests, spec,
               online_config=OnlineConfig(swap_features=("country_risk", "device_score"))),
        labels,
    )
    assert impact.flips > 0
    assert impact.flips == impact.flips_up + impact.flips_down
    assert impact.flips_up > 0 and impact.flips_down > 0
    assert impact.auc_gap > 0.1, "reading two features in the wrong slots should cost real AUC"
    assert impact.worst and impact.worst[0]["delta"] != 0


def test_a_feature_that_differs_everywhere_can_change_no_decision(store, requests, spec,
                                                                 model, labels):
    """The reason severity comes from the decision rather than from the divergence."""
    rounded = paired(store, requests, spec, online_config=OnlineConfig(round_digits=2))
    parities = {item.feature: item for item in compare_features(rounded)}
    impact = measure_impact(model, rounded, labels)
    assert parities["device_score"].mismatch_rate > 0.5
    assert impact.flip_rate < 0.01


def test_imputation_at_serving_is_counted(store, requests, spec, model):
    impact = measure_impact(
        model, paired(store, requests, spec,
                      online_config=OnlineConfig(device_score_default=None)))
    assert impact.online_imputed_cells > 0
    assert impact.offline_imputed_cells == 0


# ----------------------------------------------------------------------- referee


def test_the_referee_agrees_with_both_paths_on_a_correct_platform(store, requests, spec):
    judged = arbitrate(store, requests, spec, sample=120)
    verdicts = blame(*(lambda p: (p.offline, p.online))(paired(store, requests, spec)),
                     judged, spec)
    assert all(entry["deviating_side"] == "neither" for entry in verdicts.values())


def test_the_referee_blames_training_for_the_leak(store, requests, spec):
    judged = arbitrate(store, requests, spec, sample=120)
    pair = paired(store, requests, spec, offline_config=OfflineConfig(as_of=False))
    verdicts = blame(pair.offline, pair.online, judged, spec)
    assert verdicts["txn_count_7d"]["deviating_side"] == "training"
    assert verdicts["txn_count_7d"]["serving_matches_spec"] == 1.0
    assert verdicts["txn_count_7d"]["training_matches_spec"] < 1.0


def test_the_referee_blames_serving_for_a_short_window(store, requests, spec):
    judged = arbitrate(store, requests, spec, sample=120)
    pair = paired(store, requests, spec, online_config=OnlineConfig(window_days=5))
    verdicts = blame(pair.offline, pair.online, judged, spec)
    assert verdicts["txn_count_7d"]["deviating_side"] == "serving"
    assert verdicts["txn_count_7d"]["training_matches_spec"] == 1.0


def test_those_two_scenarios_are_indistinguishable_without_the_referee(store, requests, spec):
    """The argument for the third implementation, stated as a test.

    Both scenarios produce the same paired signature: several window aggregates, one sided, a
    variable ratio. Parity cannot separate them and the fixes are opposite.
    """
    leak = {item.feature: item for item in compare_features(
        paired(store, requests, spec, offline_config=OfflineConfig(as_of=False)))}
    short = {item.feature: item for item in compare_features(
        paired(store, requests, spec, online_config=OnlineConfig(window_days=5)))}
    for name in ("txn_count_7d", "amount_sum_7d"):
        assert leak[name].online_lower_share == short[name].online_lower_share == 1.0
        assert not leak[name].ratio_is_constant
        assert not short[name].ratio_is_constant


def test_the_referee_is_an_independent_implementation(store, requests, spec):
    """Spot check one request by hand, so the arbiter is not merely self-consistent."""
    row = requests.iloc[3].to_dict()
    judged = arbitrate_one(store, row, spec.semantics)
    events = store.events
    mine = events[(events["entity_id"] == row["entity_id"])
                  & (events["event_ts"] >= row["decision_ts"] - 7 * 86_400)
                  & (events["event_ts"] < row["decision_ts"])]
    assert judged["txn_count_7d"] == float(len(mine))
    assert judged["amount_sum_7d"] == float(mine["amount_minor"].sum() if len(mine) else 0.0)
    assert judged["amount_minor"] == float(min(int(row["amount_minor"]),
                                               spec.semantics.clip_amount_to))


def test_the_referee_sample_is_reproducible(store, requests, spec):
    first = arbitrate(store, requests, spec, sample=50, seed=7)
    second = arbitrate(store, requests, spec, sample=50, seed=7)
    assert first.equals(second)
    other = arbitrate(store, requests, spec, sample=50, seed=8)
    assert not first["request_id"].equals(other["request_id"])


def test_the_referee_can_arbitrate_everything(store, requests, spec):
    judged = arbitrate(store, requests.head(30), spec, sample=None)
    assert len(judged) == 30
    assert not np.isnan(judged["txn_count_7d"].to_numpy()).any()
