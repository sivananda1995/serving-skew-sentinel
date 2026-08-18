"""The model is not the point of this repository, but three of its properties are load-bearing.

Every impact number published here is a difference between two scores from one model, so the model
has to be the same model on every machine, the design matrix has to be a property of the spec rather
than of the sample, and the operating point has to hold still. Those three are what this file tests.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from skewsentinel.errors import ModelError
from skewsentinel.model import auc, train
from skewsentinel.spec import FeatureSpec


def test_the_operating_point_comes_from_the_spec_and_not_from_the_data(model, spec):
    """A threshold refitted at audit time makes the flip count unreadable.

    If the threshold moved with the data, a change in the number of flipped decisions between two
    runs could mean the pipeline broke or could mean the operating point shifted, and the report
    would have no way to say which. So the spec declares it.
    """
    assert model.threshold == spec.threshold
    assert model.notes["threshold_source"] == "spec"


def test_the_declared_threshold_still_matches_what_the_calibration_would_choose(model):
    """A guard on the fixture, not on the model.

    The declared threshold in `specs/fraud.yaml` was produced by this calibration and pinned. If the
    world generator changes and the score distribution moves, the two drift apart and this fails,
    which is the signal that the pinned number needs re-deriving. That is exactly how the population
    drift in the control scenario was found: a fixture changed and nothing said so.
    """
    calibrated = model.notes["calibrated_threshold"]
    assert abs(model.threshold - calibrated) < 0.02, (
        f"the spec declares {model.threshold} and the fit would choose {calibrated}; "
        "re-derive the pinned value in specs/fraud.yaml"
    )
    assert 0.03 < model.alert_rate < 0.08, "the realised alert rate should be near the 5% target"


def test_the_fit_is_deterministic(honest, labels, spec):
    first = train(honest, labels, spec)
    second = train(honest, labels, spec)
    assert np.array_equal(first.coefficients, second.coefficients)
    assert first.intercept == second.intercept
    assert first.threshold == second.threshold


def test_the_design_columns_come_from_the_spec_in_the_spec_order(model, spec):
    """A one-hot encoder fitted on the sample encodes whichever categories turned up."""
    vocabulary = next(f for f in spec.features if f.kind == "categorical").vocabulary
    assert model.columns[: len(spec.numeric)] == spec.numeric
    assert list(model.columns[len(spec.numeric):]) == [
        f"merchant_category={category}" for category in vocabulary
    ]


def test_a_frame_with_its_columns_reordered_produces_the_same_matrix(model, honest):
    straight, _ = model.design(honest)
    shuffled, _ = model.design(honest[list(reversed(list(honest.columns)))])
    assert np.array_equal(straight, shuffled)


def test_a_value_outside_the_vocabulary_is_counted_rather_than_encoded(model, honest):
    """It gets an all-zero block, which is a decision nobody made, so it is reported."""
    frame = honest.copy()
    frame.loc[frame.index[:5], "merchant_category"] = "crypto"
    matrix, report = model.design(frame)
    assert report.unknown_categories == 5
    categorical_block = matrix[:5, len(model.spec.numeric):]
    assert categorical_block.sum() == 0.0


def test_an_imputed_cell_is_counted_because_a_silent_default_is_the_bug_being_hunted(model, honest):
    frame = honest.copy()
    frame.loc[frame.index[:3], "device_score"] = np.nan
    _, report = model.design(frame)
    assert report.imputed_cells == 3
    assert report.imputed_rows == 3


def test_two_holes_in_one_row_count_as_two_cells_and_one_row(model, honest):
    frame = honest.copy()
    frame.loc[frame.index[0], ["device_score", "country_risk"]] = np.nan
    _, report = model.design(frame)
    assert (report.imputed_cells, report.imputed_rows) == (2, 1)


def test_scoring_a_frame_that_lost_a_feature_says_which_one(model, honest):
    with pytest.raises(ModelError) as excinfo:
        model.score(honest.drop(columns=["device_score"]))
    assert "device_score" in str(excinfo.value)


def test_scoring_against_a_changed_spec_says_the_spec_changed(model, honest, spec):
    """The failure mode is a model artefact and a spec file that were deployed out of step."""
    widened = replace(
        spec, features=(*spec.features, FeatureSpec(name="added_later", unit="count"))
    )
    stale = replace(model, spec=widened)
    with pytest.raises(ModelError, match="spec changed"):
        stale.score(honest.assign(added_later=0.0))


def test_the_score_is_a_sigmoid_of_a_linear_combination(model, honest):
    """Which is the fact `attribute.py` exploits to make exact Shapley affordable."""
    matrix, _ = model.design(honest.head(50))
    logit = matrix @ model.coefficients + model.intercept
    expected = 1.0 / (1.0 + np.exp(-logit))
    assert np.allclose(model.score(honest.head(50)).probability, expected)


def test_decisions_are_taken_at_the_threshold_inclusively(model, honest):
    scored = model.score(honest.head(200))
    taken = scored.decisions(model.threshold)
    assert np.array_equal(taken, (scored.probability >= model.threshold).astype(np.int64))


def test_training_refuses_a_single_class_and_a_length_mismatch(honest, labels, spec):
    with pytest.raises(ModelError, match="all one class"):
        train(honest, np.zeros(len(honest), dtype=np.int64), spec)
    with pytest.raises(ModelError, match="label"):
        train(honest, labels[:-1], spec)


def test_auc_is_a_half_on_a_constant_score_and_one_on_a_perfect_one():
    labels = np.array([0, 0, 1, 1])
    assert auc(labels, np.array([0.3, 0.3, 0.3, 0.3])) == pytest.approx(0.5)
    assert auc(labels, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)


def test_the_model_json_carries_the_pair_of_thresholds(model):
    payload = model.to_json()
    assert payload["threshold"] == model.threshold
    assert payload["notes"]["calibrated_threshold"] == model.notes["calibrated_threshold"]
    assert payload["design_columns"] == list(model.columns)
