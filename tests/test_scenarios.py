"""The end to end claim: every injected skew gets the cause the scenario declares.

This is the test that would fail if a rule were tuned to pass one case and broke another, and it
runs the same code path as the published matrix. A tool whose examples come from one harness and
whose tests come from another has two behaviours, and the published one is the one nobody checks.
"""

from __future__ import annotations

import pytest

from skews import SCENARIOS, build_case
from skewsentinel import ModelSpec, audit
from skewsentinel.findings import CAUSES


@pytest.fixture(scope="module")
def run(store, requests, spec, model, labels):
    cache: dict[str, dict] = {}

    def _run(slug: str, referee_sample: int | None = 200) -> dict:
        key = f"{slug}:{referee_sample}"
        if key not in cache:
            scenario, stream, use_spec = build_case(slug, store, requests, spec)
            result = audit(store, stream, use_spec, model,
                           offline_config=scenario.offline, online_config=scenario.online,
                           labels=labels, referee_sample=referee_sample)
            cache[key] = result.to_json()
        return cache[key]

    return _run


@pytest.mark.parametrize("slug", sorted(SCENARIOS))
def test_each_scenario_names_exactly_the_causes_it_declares(slug, run):
    payload = run(slug)
    found = sorted({finding["cause"] for finding in payload["findings"]})
    assert found == sorted(set(SCENARIOS[slug].expected))


@pytest.mark.parametrize("slug", sorted(SCENARIOS))
def test_each_scenario_gets_the_drift_verdict_it_declares(slug, run):
    payload = run(slug)
    assert payload["discriminator"]["drift"] == SCENARIOS[slug].expect_drift


@pytest.mark.parametrize("slug", sorted(SCENARIOS))
def test_every_scenario_has_a_story_and_a_declared_expectation(slug):
    scenario = SCENARIOS[slug]
    assert scenario.story.endswith("."), "the story is prose in the matrix, so punctuate it"
    assert scenario.title and scenario.slug == slug
    for cause in scenario.expected:
        assert cause in CAUSES, f"{slug} expects {cause}, which is not a declared cause"


def test_every_declared_cause_has_a_scenario_that_produces_it():
    """A cause with no injector is a claim with no evidence."""
    produced = {cause for scenario in SCENARIOS.values() for cause in scenario.expected}
    # `unexplained_skew` is the fallback for a shape no rule describes, and `population_drift` is
    # reported by the drift half rather than by the classifier. Both are covered by hand-built
    # evidence in test_diagnose.py and test_attribute_and_drift.py.
    assert set(CAUSES) - produced == {"unexplained_skew", "population_drift"}


def test_the_control_is_silent_and_the_verdict_says_so(run):
    payload = run("clean")
    assert payload["findings"] == []
    assert payload["verdict"] == "parity"
    assert payload["impact"]["flips"] == 0
    assert payload["impact"]["auc_gap"] == 0.0


def test_the_two_confusable_window_scenarios_are_separated_by_arbitration(run):
    leak = run("time_travel_leak")
    short = run("short_window")
    assert leak["findings"][0]["cause"] == "time_travel_leak"
    assert leak["findings"][0]["blamed_side"] == "training"
    assert short["findings"][0]["cause"] == "window_mismatch"
    assert short["findings"][0]["blamed_side"] == "serving"


def test_without_arbitration_both_collapse_to_the_same_verdict(run):
    """Which is the argument for the referee, asserted rather than claimed."""
    leak = run("time_travel_leak", referee_sample=None)
    short = run("short_window", referee_sample=None)
    assert {finding["cause"] for finding in leak["findings"]} == {"unexplained_skew"}
    assert {finding["cause"] for finding in short["findings"]} == {"unexplained_skew"}


def test_the_two_cost_currencies_do_not_rank_the_scenarios_the_same_way(run):
    """Which is why the report carries both, and why neither one alone sets the severity.

    AUC gap answers "how much worse is this model", and flip rate answers "how many decisions came
    out differently". They disagree, and the disagreement is not a rounding artefact: the scenario
    that costs the most accuracy is not the scenario that changes the most decisions, and the
    sentinel scenario is near the top on decisions while being an order of magnitude cheaper on
    AUC. A tool that ranked incidents by one of these numbers would triage the queue wrong.
    """
    gaps = {slug: run(slug)["impact"]["auc_gap"] for slug in SCENARIOS}
    flips = {slug: run(slug)["impact"]["flip_rate"] for slug in SCENARIOS}
    by_auc = sorted(SCENARIOS, key=lambda slug: -gaps[slug])
    by_flips = sorted(SCENARIOS, key=lambda slug: -flips[slug])

    assert by_auc[0] == "unit_seconds_ms", "a unit error on the whole column is the costliest"
    assert gaps["unit_seconds_ms"] > 0.2
    assert gaps["slot_swap"] > 0.2, "the slot swap is in the same class of damage"
    assert by_auc[0] != by_flips[0], "the two currencies disagree about the worst scenario"
    assert "sentinel_999" in by_flips[:2], "few requests, many changed decisions"
    assert gaps["sentinel_999"] < gaps["slot_swap"] / 3, "and it is cheap measured by AUC"


def test_a_scenario_can_differ_on_most_requests_and_change_no_decision(run):
    payload = run("json_rounding")
    worst = max(item["mismatch_rate"] for item in payload["parity"])
    assert worst > 0.5
    assert payload["impact"]["flip_rate"] < 0.01
    assert all(finding["severity"] != "blocking" for finding in payload["findings"])


def test_a_scenario_can_differ_on_few_requests_and_change_many_decisions(run):
    payload = run("sentinel_999")
    worst = max(item["mismatch_rate"] for item in payload["parity"])
    assert worst < 0.15
    assert payload["impact"]["flip_rate"] > 0.05
    assert payload["findings"][0]["severity"] == "blocking"


def test_the_same_injection_under_two_specs_gives_two_answers(run):
    """The tool applies a decision about tolerance; it does not make one."""
    silent = run("float32_serving")
    loud = run("float32_zero_tolerance")
    assert silent["findings"] == []
    assert {finding["cause"] for finding in loud["findings"]} == {"precision_loss"}
    assert loud["findings"][0]["severity"] == "expected"


def test_the_scenario_registry_refuses_an_unknown_name(store, requests, spec):
    with pytest.raises(KeyError) as excinfo:
        build_case("not_a_scenario", store, requests, spec)
    assert "slot_swap" in str(excinfo.value), "the error should list what is available"


def test_the_matrix_uses_one_model_for_every_scenario(model, spec):
    """Refitting per scenario would let the model absorb the injected skew."""
    assert model.spec.names == ModelSpec.load("specs/fraud.yaml").names
    assert model.training_auc > 0.7
