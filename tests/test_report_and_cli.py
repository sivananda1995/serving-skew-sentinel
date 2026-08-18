"""The report and the command line, which are the only parts anybody actually sees.

Two claims are tested here that are easy to leave untested and expensive to get wrong.

**Every renderer states what was not established.** A verdict of "parity" that does not say whether
the referee ran or whether drift was measured is a verdict somebody will one day quote back during
an incident review. So the caveat line is asserted, not just produced.

**The exit code is the interface.** A CI gate that cannot tell "the model is being fed the wrong
features" from "the tool crashed" is a gate that gets switched off after the first false alarm.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from skews import build_case
from skewsentinel import audit
from skewsentinel.cli import build_parser, main
from skewsentinel.report import read_json, render_html, render_markdown, write

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def payloads(store, requests, spec, model, labels):
    """One skewed payload and one clean one, both with everything switched on."""
    out = {}
    for slug in ("unit_seconds_ms", "clean"):
        scenario, stream, use_spec = build_case(slug, store, requests, spec)
        result = audit(store, stream, use_spec, model, offline_config=scenario.offline,
                       online_config=scenario.online, labels=labels, referee_sample=120)
        out[slug] = result.to_json()
    return out


# ------------------------------------------------------------------ markdown


def test_the_markdown_leads_with_the_decision_count_not_the_feature_count(payloads):
    """A pull request comment that leads with "3 features differ" has said nothing actionable."""
    text = render_markdown(payloads["unit_seconds_ms"])
    head = text.split("\n\n")[0] + text.split("\n\n")[1]
    assert "decision(s) change" in head
    assert "threshold" in head


def test_the_markdown_says_what_was_not_established(payloads):
    text = render_markdown(payloads["unit_seconds_ms"])
    assert "arbitrated against the declared semantics" in text
    assert "drift measured on the serving vectors" in text


def test_the_markdown_of_a_clean_run_says_so_in_words(payloads):
    text = render_markdown(payloads["clean"])
    assert "No findings" in text
    assert "Every feature that disagrees" not in text, "there is no such table when none disagree"


def test_the_markdown_names_the_blamed_side_in_prose(payloads):
    text = render_markdown(payloads["unit_seconds_ms"])
    assert "the serving path deviates from the declared semantics" in text


def test_the_markdown_carries_both_attribution_methods_and_their_gap(payloads):
    text = render_markdown(payloads["unit_seconds_ms"])
    assert "| feature | exact Shapley | one at a time | difference |" in text
    assert "sum to the whole score gap by construction" in text


def test_a_run_without_labels_omits_the_auc_line_rather_than_printing_a_zero(
        store, requests, spec, model):
    scenario, stream, use_spec = build_case("unit_seconds_ms", store, requests, spec)
    payload = audit(store, stream, use_spec, model, offline_config=scenario.offline,
                    online_config=scenario.online, labels=None, referee_sample=0).to_json()
    assert payload["impact"]["offline_auc"] is None
    assert "AUC on training features" not in render_markdown(payload)


def test_a_run_without_arbitration_says_no_side_is_blamed(store, requests, spec, model):
    scenario, stream, use_spec = build_case("unit_seconds_ms", store, requests, spec)
    payload = audit(store, stream, use_spec, model, offline_config=scenario.offline,
                    online_config=scenario.online, referee_sample=None, drift=False).to_json()
    text = render_markdown(payload)
    assert "no arbitration was run, so no side is blamed" in text
    assert "drift was not measured" in text


# ------------------------------------------------------------------ html


def test_the_html_is_one_file_with_no_external_asset(payloads):
    page = render_html(payloads["unit_seconds_ms"], "2026-08-18T00:00:00Z", "1.0.0",
                       deltas=[-0.2, -0.1, 0.0, 0.1])
    assert page.startswith("<!doctype html>")
    for forbidden in ("<script", "src=\"http", "href=\"http", "@import", "<link"):
        assert forbidden not in page, f"the report must not reach the network: {forbidden}"


def test_every_class_used_in_the_markup_has_a_rule_in_the_stylesheet(payloads):
    """The scar this test exists for: a shared class name rendered the verdict green on green.

    Two rules of equal specificity, the later one won, and the badge came out green on green. It was
    invisible in the source and only showed up in a browser's computed styles. The general form of
    that bug is a class that the markup uses and the stylesheet does not define, or defines twice
    under different meanings, so the test is: collect the classes the markup applies, collect the
    ones the stylesheet defines, and require the first to be a subset of the second. Colour states
    also have to stay in their own namespace, which is why cell states are all `cell-` prefixed.
    """
    page = render_html(payloads["unit_seconds_ms"], "2026-08-18T00:00:00Z")
    body = page.split("</style>", 1)[1]
    used = {token for attribute in re.findall(r"class=['\"]([^'\"]+)['\"]", body)
            for token in attribute.split()}
    defined = set(re.findall(r"\.([a-zA-Z][\w-]*)", page.split("</style>", 1)[0]))
    assert used, "the page applies no classes at all, which means the markup changed shape"
    assert used <= defined, f"styled by nothing: {sorted(used - defined)}"

    badge_states = {token for attribute in re.findall(r"class=['\"]badge ([a-z]+)['\"]", body)
                    for token in attribute.split()}
    cell_states = {token for token in used if token.startswith("cell-")}
    assert badge_states and cell_states
    assert not badge_states & cell_states, "a badge state and a cell state share a class name"
    assert 'class="badge bad"' in page


def test_the_html_escapes_a_value_that_came_from_the_data(payloads):
    hostile = json.loads(json.dumps(payloads["unit_seconds_ms"]))
    hostile["spec"]["name"] = "<script>alert(1)</script>"
    page = render_html(hostile, "2026-08-18T00:00:00Z")
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page


def test_the_html_of_a_clean_run_says_so_rather_than_rendering_an_empty_page(payloads):
    """It still draws the parity chart: "every feature agrees" is a result, not an absence."""
    page = render_html(payloads["clean"], "2026-08-18T00:00:00Z")
    assert 'class="badge ok"' in page
    assert "No findings. Every feature agrees within its declared tolerance" in page
    assert "No attribution: the two paths produced the same vector." in page
    assert "0 of 9" in page, "the tile should say how many of the declared features disagree"


def test_the_html_footer_carries_the_version_and_the_elapsed_time(payloads):
    page = render_html(payloads["unit_seconds_ms"], "2026-08-18T00:00:00Z", "9.9.9")
    assert "skewsentinel 9.9.9" in page
    assert "ms ·" in page


# ------------------------------------------------------------------ write and read


def test_write_creates_the_parent_directory_and_read_json_survives_a_broken_file(tmp_path):
    target = write(tmp_path / "deep" / "nested" / "report.json", json.dumps({"a": 1}))
    assert read_json(target) == {"a": 1}
    assert read_json(tmp_path / "absent.json") is None
    assert read_json(write(tmp_path / "bad.json", "{not json")) is None


# ------------------------------------------------------------------ the parser


def test_the_parser_requires_a_verb():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


@pytest.mark.parametrize("verb", ["audit", "parity", "arbitrate", "explain"])
def test_every_verb_parses_with_no_further_arguments(verb):
    args = build_parser().parse_args([verb])
    assert args.command == verb
    assert args.scenario == "clean"
    assert args.spec == "specs/fraud.yaml"


def test_the_default_gate_is_blocking_only():
    """A team that has just switched this on wants blocking findings, not every warning."""
    assert build_parser().parse_args(["audit"]).fail_on == "blocking"


def test_an_unknown_scenario_is_a_usage_error_rather_than_a_crash(capsys):
    code = main(["parity", "--scenario", "nope"])
    assert code == 2
    assert "unknown scenario" in capsys.readouterr().err


def test_an_absent_spec_file_is_a_usage_error(capsys):
    code = main(["parity", "--spec", "specs/does_not_exist.yaml"])
    assert code == 2
    assert "does_not_exist" in capsys.readouterr().err


# ------------------------------------------------------------------ the commands


def test_audit_on_the_control_prints_the_silent_line_and_returns_zero(capsys):
    code = main(["audit", "--scenario", "clean"])
    out = capsys.readouterr().out
    assert code == 0
    assert "verdict:  parity" in out
    assert "every feature agrees within its declared tolerance" in out


def test_audit_on_a_blocking_skew_returns_one_and_names_the_side(capsys):
    code = main(["audit", "--scenario", "unit_seconds_ms", "--labels"])
    out = capsys.readouterr().out
    assert code == 1
    assert "[x] unit_mismatch (serving deviates)" in out
    assert "auc:" in out


def test_fail_on_none_reports_the_finding_and_still_returns_zero(capsys):
    code = main(["audit", "--scenario", "unit_seconds_ms", "--fail-on", "none"])
    assert code == 0
    assert "[x] unit_mismatch" in capsys.readouterr().out


def test_fail_on_warning_catches_a_scenario_that_blocking_lets_through(capsys):
    """`clip_missing` is a warning, so the two gates disagree about it, which is the point."""
    lenient = main(["audit", "--scenario", "json_rounding", "--fail-on", "blocking"])
    strict = main(["audit", "--scenario", "json_rounding", "--fail-on", "warning"])
    capsys.readouterr()
    assert (lenient, strict) == (0, 1)


def test_audit_writes_the_three_artefacts_it_is_asked_for(tmp_path, capsys):
    main(["audit", "--scenario", "slot_swap", "--labels",
          "--out", str(tmp_path / "audit.json"),
          "--markdown", str(tmp_path / "audit.md"),
          "--html", str(tmp_path / "audit.html")])
    capsys.readouterr()
    payload = json.loads((tmp_path / "audit.json").read_text())
    assert payload["findings"][0]["cause"] == "feature_slot_swap"
    assert "decision(s) change" in (tmp_path / "audit.md").read_text()
    assert (tmp_path / "audit.html").read_text().startswith("<!doctype html>")


def test_audit_json_is_the_whole_payload_and_parses(capsys):
    main(["audit", "--scenario", "clean", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) >= {"verdict", "impact", "parity", "findings", "arbitration",
                            "discriminator", "spec"}


def test_parity_prints_one_row_per_declared_feature(capsys, spec):
    main(["parity", "--scenario", "unit_seconds_ms"])
    out = capsys.readouterr().out
    for name in spec.names:
        assert name in out
    assert "1000" in out, "the ratio column should show the unit factor"


def test_arbitrate_names_the_deviating_side_per_feature(capsys):
    main(["arbitrate", "--scenario", "short_window"])
    out = capsys.readouterr().out
    assert "deviating side" in out
    assert "serving" in out


def test_explain_shows_both_methods_and_the_amount_one_of_them_misses(capsys):
    main(["explain", "--scenario", "slot_swap"])
    out = capsys.readouterr().out
    assert "exact shapley" in out and "one at a time" in out
    assert "missing it by" in out
    assert "disagree about the top feature" in out


def test_explain_on_the_control_has_nothing_to_attribute(capsys):
    code = main(["explain", "--scenario", "clean"])
    assert code == 0
    assert "same vector" in capsys.readouterr().out or "nothing to attribute" in (
        capsys.readouterr().out)


def test_the_version_flag_prints_the_package_version(capsys):
    from skewsentinel.version import __version__
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_the_module_is_runnable_without_installing_the_console_script():
    """`python -m skewsentinel.cli` has to work, because that is what CI does before an install."""
    finished = subprocess.run(
        [sys.executable, "-m", "skewsentinel.cli", "audit", "--scenario", "clean"],
        cwd=ROOT, capture_output=True, text=True, timeout=300, check=False,
    )
    assert finished.returncode == 0, finished.stderr
    assert "verdict:  parity" in finished.stdout
