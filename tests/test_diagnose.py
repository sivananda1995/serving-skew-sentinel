"""Classifier tests, mostly against hand-built evidence.

Hand-built evidence is the reason the diagnosis is a separate module. Every rule is pinned
against a case whose verdict is obvious by construction, including the rules that must *not*
fire, and none of it needs a replay. Then the same rules run against the injected scenarios in
test_scenarios.py, so the classifier is not merely self-consistent but right about real
pipelines.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from skewsentinel.compare import FeatureParity, Impact
from skewsentinel.diagnose import diagnose, find_slot_swaps
from skewsentinel.replay import Replay
from skewsentinel.spec import FeatureSpec, ModelSpec


def make_spec(*features: FeatureSpec) -> ModelSpec:
    return ModelSpec(features=features or (FeatureSpec("a"),), threshold=0.5)


def make_replay(spec: ModelSpec, offline: dict, online: dict, rows: int = 100) -> Replay:
    from skewsentinel.offline import OfflineConfig
    from skewsentinel.online import OnlineConfig

    keys = pd.DataFrame({
        "request_id": np.arange(rows),
        "entity_id": np.arange(rows),
        "decision_ts": np.arange(rows) + 1_000_000,
    })
    left = keys.copy()
    right = keys.copy()
    for name, values in offline.items():
        left[name] = values
    for name, values in online.items():
        right[name] = values
    return Replay(requests=keys, offline=left, online=right,
                  offline_config=OfflineConfig(), online_config=OnlineConfig(), spec=spec)


def parity(feature: str, rows: int = 100, **kwargs) -> FeatureParity:
    entry = FeatureParity(feature=feature, kind=kwargs.pop("kind", "numeric"),
                          unit=kwargs.pop("unit", "none"),
                          tolerance=kwargs.pop("tolerance", 0.0), rows=rows)
    for name, value in kwargs.items():
        setattr(entry, name, value)
    return entry


def impact(**kwargs) -> Impact:
    """An Impact built by hand.

    `flip_rate` is a property derived from `flips` and `rows`, so a test that wants a rate sets
    the flips instead. Keeping it derived rather than stored is what stops a report from ever
    quoting a rate that does not match its own counts.
    """
    kwargs.pop("flip_rate", None)
    entry = Impact(rows=kwargs.pop("rows", 100), threshold=0.5)
    for name, value in kwargs.items():
        setattr(entry, name, value)
    return entry


def causes(findings) -> list[str]:
    return [finding.cause for finding in findings]


# --------------------------------------------------------------------- clean cases


def test_agreement_produces_no_findings():
    spec = make_spec(FeatureSpec("a"))
    replay = make_replay(spec, {"a": np.ones(100)}, {"a": np.ones(100)})
    assert diagnose(replay, [parity("a")], impact()) == []


# ------------------------------------------------------------------------ each rule


def test_a_constant_ratio_is_a_unit_mismatch():
    spec = make_spec(FeatureSpec("t", unit="seconds"))
    values = np.arange(1, 101, dtype=float)
    replay = make_replay(spec, {"t": values}, {"t": values * 1000})
    entry = parity("t", unit="seconds", mismatches=100, median_ratio=1000.0,
                   ratio_is_constant=True, ratio_name="milliseconds where seconds were expected",
                   online_lower_share=0.0, max_abs_diff=99_000.0)
    findings = diagnose(replay, [entry], impact(flips=5, flip_rate=0.05))
    assert causes(findings) == ["unit_mismatch"]
    assert findings[0].severity == "blocking"
    assert findings[0].detail.structural


def test_a_unit_mismatch_stays_blocking_even_with_no_flips():
    """A structural defect is one bad week away from mattering."""
    spec = make_spec(FeatureSpec("t", unit="seconds"))
    values = np.arange(1, 101, dtype=float)
    replay = make_replay(spec, {"t": values}, {"t": values * 1000})
    entry = parity("t", mismatches=100, median_ratio=1000.0, ratio_is_constant=True,
                   ratio_name="milliseconds where seconds were expected", online_lower_share=0.0)
    findings = diagnose(replay, [entry], impact(flips=0, flip_rate=0.0))
    assert findings[0].severity == "blocking"


def test_two_features_holding_each_others_values_is_a_swap():
    spec = make_spec(FeatureSpec("a"), FeatureSpec("b"))
    left = np.linspace(0, 1, 100)
    right = np.linspace(5, 9, 100)
    replay = make_replay(spec, {"a": left, "b": right}, {"a": right, "b": left})
    parities = [parity("a", mismatches=100, max_abs_diff=8.0),
                parity("b", mismatches=100, max_abs_diff=8.0)]
    findings = diagnose(replay, parities, impact(flips=20, flip_rate=0.2))
    assert causes(findings) == ["feature_slot_swap"]
    assert set(findings[0].features) == {"a", "b"}
    assert findings[0].evidence["crossed_share"] == 1.0


def test_a_swap_is_not_also_reported_as_two_content_differences():
    spec = make_spec(FeatureSpec("a"), FeatureSpec("b"))
    left = np.linspace(0, 1, 100)
    right = np.linspace(5, 9, 100)
    replay = make_replay(spec, {"a": left, "b": right}, {"a": right, "b": left})
    findings = diagnose(replay, [parity("a", mismatches=100), parity("b", mismatches=100)],
                        impact(flips=20, flip_rate=0.2))
    assert len(findings) == 1


def test_two_unrelated_differences_are_not_a_swap():
    spec = make_spec(FeatureSpec("a"), FeatureSpec("b"))
    replay = make_replay(spec, {"a": np.ones(100), "b": np.zeros(100)},
                         {"a": np.full(100, 2.0), "b": np.full(100, 3.0)})
    assert find_slot_swaps(replay, {"a": parity("a", mismatches=100),
                                    "b": parity("b", mismatches=100)}) == []


def test_a_missing_value_on_one_side_is_a_default_mismatch():
    spec = make_spec(FeatureSpec("s"))
    online = np.ones(100)
    online[:9] = np.nan
    replay = make_replay(spec, {"s": np.ones(100)}, {"s": online})
    entry = parity("s", mismatches=9, online_missing=9, offline_missing=0)
    findings = diagnose(replay, [entry], impact(flips=2, flip_rate=0.02,
                                                online_imputed_cells=9))
    assert causes(findings) == ["default_value_mismatch"]
    assert findings[0].evidence["imputed_cells_at_serving"] == 9


def test_an_out_of_range_constant_is_a_sentinel():
    spec = make_spec(FeatureSpec("s"))
    offline = np.linspace(0, 1, 100)
    online = offline.copy()
    online[:10] = -999.0
    replay = make_replay(spec, {"s": offline}, {"s": online})
    entry = parity("s", mismatches=10, max_abs_diff=1000.0)
    findings = diagnose(replay, [entry], impact(flips=9, flip_rate=0.09))
    assert causes(findings) == ["sentinel_value"]
    assert findings[0].evidence["sentinel"] == -999.0


def test_a_cap_on_one_side_is_a_missing_transform():
    spec = make_spec(FeatureSpec("amount"))
    offline = np.linspace(0, 200, 100)
    online = offline.copy()
    offline = np.minimum(offline, 100.0)
    replay = make_replay(spec, {"amount": offline}, {"amount": online})
    entry = parity("amount", mismatches=int((offline != online).sum()), max_abs_diff=100.0)
    findings = diagnose(replay, [entry], impact(flips=6, flip_rate=0.06))
    assert causes(findings) == ["transform_missing"]
    assert findings[0].evidence["cap"] == 100.0


def test_a_constant_on_each_side_is_two_competing_defaults():
    spec = make_spec(FeatureSpec("risk"))
    offline = np.linspace(0.1, 0.6, 100)
    online = offline.copy()
    offline[:12] = 0.0
    online[:12] = 0.22
    replay = make_replay(spec, {"risk": offline}, {"risk": online})
    entry = parity("risk", mismatches=12, max_abs_diff=0.22)
    findings = diagnose(replay, [entry], impact(flips=0, flip_rate=0.0))
    assert causes(findings) == ["lookup_default_mismatch"]
    assert findings[0].evidence["training_default"] == 0.0
    assert findings[0].evidence["serving_default"] == 0.22


def test_a_coarse_grid_at_serving_is_rounding_at_the_boundary():
    spec = make_spec(FeatureSpec("s"))
    offline = np.linspace(0.001, 0.999, 100)
    online = np.round(offline, 2)
    replay = make_replay(spec, {"s": offline}, {"s": online})
    entry = parity("s", mismatches=int((offline != online).sum()), max_abs_diff=0.005)
    findings = diagnose(replay, [entry], impact(flips=0, flip_rate=0.0))
    assert causes(findings) == ["rounding_at_boundary"]
    assert findings[0].severity == "expected"
    assert findings[0].evidence["decimal_places"] == 2


def test_a_tiny_difference_with_no_flips_is_precision():
    spec = make_spec(FeatureSpec("s"))
    offline = np.linspace(0, 1, 100)
    online = offline + 1e-9
    replay = make_replay(spec, {"s": offline}, {"s": online})
    entry = parity("s", mismatches=100, max_abs_diff=1e-9)
    findings = diagnose(replay, [entry], impact(flips=0, flip_rate=0.0))
    assert causes(findings) == ["precision_loss"]
    assert findings[0].severity == "expected"


def test_a_new_category_is_reported_even_when_both_paths_agree():
    spec = make_spec(FeatureSpec("kind", kind="categorical", vocabulary=("a", "b")))
    labels = np.array(["a"] * 90 + ["z"] * 10, dtype=object)
    replay = make_replay(spec, {"kind": labels}, {"kind": labels})
    entry = parity("kind", kind="categorical", mismatches=0, new_categories=("z",))
    findings = diagnose(replay, [entry], impact(online_unknown_categories=10))
    assert causes(findings) == ["unseen_category"]
    assert findings[0].severity == "warning"


# ------------------------------------------------------------------ the window family


def window_case(side: str, rate: float) -> tuple:
    spec = make_spec(FeatureSpec("txn_count_7d"), FeatureSpec("amount_sum_7d"))
    rows = 100
    # Varying per row, the way a real window aggregate does. A constant column would be a
    # degenerate fixture and would exercise the wrong branch of the classifier.
    counts = np.linspace(3, 20, rows)
    offline = {"txn_count_7d": counts, "amount_sum_7d": counts * 120.0}
    online = {"txn_count_7d": counts - 2, "amount_sum_7d": counts * 120.0 - 240.0}
    replay = make_replay(spec, offline, online, rows=rows)
    parities = [
        parity("txn_count_7d", mismatches=int(rate * rows), online_lower_share=1.0,
               max_abs_diff=2.0),
        parity("amount_sum_7d", mismatches=int(rate * rows), online_lower_share=1.0,
               max_abs_diff=200.0),
    ]
    verdicts = {
        name: {"rows_arbitrated": 50, "deviating_side": side,
               "training_matches_spec": 1.0 if side == "serving" else 0.2,
               "serving_matches_spec": 0.2 if side == "serving" else 1.0}
        for name in ("txn_count_7d", "amount_sum_7d")
    }
    return replay, parities, verdicts


def test_a_one_sided_window_blamed_on_training_is_a_leak():
    replay, parities, verdicts = window_case("training", 0.85)
    findings = diagnose(replay, parities, impact(flips=20, flip_rate=0.2), verdicts)
    assert causes(findings) == ["time_travel_leak"]
    assert set(findings[0].features) == {"txn_count_7d", "amount_sum_7d"}
    assert findings[0].blamed_side == "training"


def test_a_one_sided_window_blamed_on_serving_at_a_high_rate_is_a_window_mismatch():
    replay, parities, verdicts = window_case("serving", 0.85)
    findings = diagnose(replay, parities, impact(flips=5, flip_rate=0.05), verdicts)
    assert causes(findings) == ["window_mismatch"]
    assert findings[0].blamed_side == "serving"


def test_the_same_shape_at_a_low_rate_is_a_stale_store():
    replay, parities, verdicts = window_case("serving", 0.03)
    findings = diagnose(replay, parities, impact(flips=0, flip_rate=0.0), verdicts)
    assert causes(findings) == ["stale_features"]
    assert findings[0].severity == "warning"


def test_one_incident_produces_one_finding_naming_every_feature_it_moved():
    replay, parities, verdicts = window_case("training", 0.85)
    findings = diagnose(replay, parities, impact(flips=20, flip_rate=0.2), verdicts)
    assert len(findings) == 1
    assert len(findings[0].features) == 2


def test_without_arbitration_the_window_family_is_unexplained_and_says_so():
    """The honest output when parity alone cannot name the guilty side."""
    replay, parities, _ = window_case("training", 0.85)
    findings = diagnose(replay, parities, impact(flips=20, flip_rate=0.2), None)
    assert set(causes(findings)) == {"unexplained_skew"}
    assert all(finding.confidence == "low" for finding in findings)
    assert "--referee-sample" in findings[0].evidence["why_low_confidence"]


# ------------------------------------------------------------------------ severity


def test_a_non_structural_cause_with_no_flips_is_a_warning():
    spec = make_spec(FeatureSpec("s"))
    offline = np.linspace(0, 1, 100)
    online = offline.copy()
    online[:9] = np.nan
    replay = make_replay(spec, {"s": offline}, {"s": online})
    entry = parity("s", mismatches=9, online_missing=9)
    findings = diagnose(replay, [entry], impact(flips=0, flip_rate=0.0))
    assert findings[0].severity == "warning"


def test_the_same_cause_with_flips_is_blocking():
    spec = make_spec(FeatureSpec("s"))
    offline = np.linspace(0, 1, 100)
    online = offline.copy()
    online[:9] = np.nan
    replay = make_replay(spec, {"s": offline}, {"s": online})
    entry = parity("s", mismatches=9, online_missing=9)
    findings = diagnose(replay, [entry], impact(flips=5, flip_rate=0.05))
    assert findings[0].severity == "blocking"


def test_findings_are_ranked_blocking_first():
    spec = make_spec(FeatureSpec("a"), FeatureSpec("b", kind="categorical",
                                                   vocabulary=("x", "y")))
    offline = np.linspace(0, 1, 100)
    online = offline.copy()
    online[:10] = -999.0
    labels = np.array(["x"] * 95 + ["q"] * 5, dtype=object)
    replay = make_replay(spec, {"a": offline, "b": labels}, {"a": online, "b": labels})
    parities = [parity("a", mismatches=10, max_abs_diff=1000.0),
                parity("b", kind="categorical", mismatches=0, new_categories=("q",))]
    findings = diagnose(replay, parities, impact(flips=8, flip_rate=0.08))
    assert [finding.severity for finding in findings] == ["blocking", "warning"]
