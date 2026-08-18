"""Spec tests. The spec is the only place the tool learns what a feature means, so the
refusals matter more than the accessors.
"""

from __future__ import annotations

import json

import pytest

from skewsentinel import FeatureSpec, ModelSpec, Semantics
from skewsentinel.errors import SpecError


def test_a_numeric_feature_agrees_within_its_tolerance():
    feature = FeatureSpec("amount", tolerance=0.5)
    assert feature.agrees(10.0, 10.4)
    assert not feature.agrees(10.0, 10.6)


def test_exact_by_default():
    assert not FeatureSpec("amount").agrees(1.0, 1.0000001)


def test_two_nans_are_the_same_value_and_a_nan_is_not_a_number():
    feature = FeatureSpec("score", tolerance=1.0)
    assert feature.agrees(float("nan"), float("nan"))
    assert not feature.agrees(float("nan"), 0.0)


def test_missing_on_one_side_only_never_agrees():
    feature = FeatureSpec("score", tolerance=1e6)
    assert not feature.agrees(None, 0.0)
    assert feature.agrees(None, None)


def test_a_categorical_compares_as_a_label():
    feature = FeatureSpec("kind", kind="categorical", vocabulary=("a", "b"))
    assert feature.agrees("a", "a")
    assert not feature.agrees("a", "b")


def test_a_categorical_with_no_vocabulary_is_refused():
    with pytest.raises(SpecError, match="no vocabulary"):
        FeatureSpec("kind", kind="categorical")


def test_a_categorical_with_a_tolerance_is_refused():
    with pytest.raises(SpecError, match="meaningless"):
        FeatureSpec("kind", kind="categorical", vocabulary=("a",), tolerance=0.5)


def test_an_unknown_unit_is_refused_and_says_why_units_are_declared():
    with pytest.raises(SpecError) as excinfo:
        FeatureSpec("age", unit="fortnights")
    assert "silent rescale" in str(excinfo.value)


def test_a_negative_tolerance_is_refused():
    with pytest.raises(SpecError, match="cannot be negative"):
        FeatureSpec("a", tolerance=-1.0)


def test_an_unknown_kind_is_refused():
    with pytest.raises(SpecError, match="kind"):
        FeatureSpec("a", kind="ordinal")


def test_a_model_needs_features():
    with pytest.raises(SpecError, match="no features"):
        ModelSpec(features=())


def test_duplicate_feature_names_are_refused():
    with pytest.raises(SpecError, match="duplicate"):
        ModelSpec(features=(FeatureSpec("a"), FeatureSpec("a")))


def test_a_threshold_at_an_endpoint_is_refused():
    for value in (0.0, 1.0):
        with pytest.raises(SpecError, match="strictly inside"):
            ModelSpec(features=(FeatureSpec("a"),), threshold=value)


def test_asking_for_an_unknown_feature_lists_the_known_ones():
    spec = ModelSpec(features=(FeatureSpec("a"), FeatureSpec("b")))
    with pytest.raises(SpecError) as excinfo:
        spec.feature("c")
    assert "a, b" in str(excinfo.value)


def test_a_typo_in_a_spec_field_is_refused_rather_than_ignored():
    with pytest.raises(SpecError) as excinfo:
        ModelSpec.from_dict({"features": [{"name": "a"}], "threshhold": 0.5})
    assert "threshhold" in str(excinfo.value)
    assert "silently changes what is compared" in str(excinfo.value)


def test_a_typo_in_a_feature_field_is_refused():
    with pytest.raises(SpecError, match="unknown field"):
        ModelSpec.from_dict({"features": [{"name": "a", "tolerence": 1.0}]})


def test_the_semantics_block_round_trips(tmp_path):
    path = tmp_path / "spec.json"
    path.write_text(json.dumps({
        "features": [{"name": "a", "unit": "seconds", "tolerance": 1.0}],
        "threshold": 0.3,
        "semantics": {"window_days": 3, "as_of": False, "time_unit": "milliseconds"},
    }))
    spec = ModelSpec.load(path)
    assert spec.semantics.window_days == 3
    assert spec.semantics.as_of is False
    assert spec.semantics.time_unit == "milliseconds"
    assert spec.to_json()["semantics"]["window_days"] == 3


def test_impossible_semantics_are_refused():
    with pytest.raises(SpecError, match="window_days"):
        Semantics(window_days=0)
    with pytest.raises(SpecError, match="time_unit"):
        Semantics(time_unit="fortnights")


def test_a_missing_spec_file_is_reported(tmp_path):
    with pytest.raises(SpecError, match="no feature spec"):
        ModelSpec.load(tmp_path / "absent.yaml")


def test_a_spec_that_is_not_a_mapping_is_refused(tmp_path):
    path = tmp_path / "spec.json"
    path.write_text("[1, 2]")
    with pytest.raises(SpecError, match="does not contain a mapping"):
        ModelSpec.load(path)


def test_the_shipped_spec_is_valid_and_describes_the_shipped_model(spec, model):
    """The file in specs/ is documentation people copy, so it has to load and match."""
    assert spec.name == "fraud"
    assert len(spec.features) == 9
    assert spec.names == tuple(model.spec.names)
    assert spec.semantics.as_of is True
    assert spec.feature("seconds_since_last_txn").unit == "seconds"


def test_the_shipped_spec_declares_a_tolerance_for_every_float_from_a_service(spec):
    """A score crossing a service boundary cannot be compared exactly, and the sweep in
    experiments/tolerance_cost.py is what decides the number."""
    for name in ("country_risk", "device_score"):
        assert spec.feature(name).tolerance > 0
