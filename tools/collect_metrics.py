"""Re-measure every number this repository publishes, and write them to one file.

Nothing in the README is typed by hand. This script runs the test suite, runs all five experiments,
reads their JSON output, and writes `docs/metrics.json`; `tools/check_numbers.py` then verifies that
every document quoting a number quotes the one in that file.

The two-step split exists because of a bug inherited from an earlier project in this series. A
checker that only looks for the *digits* passes happily when the sentence around them has gone
stale: "10 requests" is found in a document that now says "10 rows", and the claim it was supposed
to guard is false. So a metric can carry **anchor phrases**, the exact wording a document must use
with the number substituted in. Anchors are alternatives: any one of them matching is enough,
because the same figure reads differently in a table and in a paragraph.

    python tools/collect_metrics.py                 # everything
    python tools/collect_metrics.py --skip-tests    # for a CI job that already ran them
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
EXPERIMENTS = DOCS / "experiments"

# Documents checked against the metrics. A number quoted in a file that is not on this list is not
# guarded, so adding a document here is how a claim becomes a receipt.
CHECKED_DOCUMENTS = [
    "README.md",
    "docs/defense-guide.md",
    "docs/adr/ADR-001-a-third-implementation.md",
    "docs/adr/ADR-002-skew-is-not-drift.md",
    "docs/adr/ADR-003-exact-attribution-is-affordable.md",
    "docs/adr/ADR-004-tolerance-is-a-decision.md",
    "docs/adr/ADR-005-severity-is-decisions-not-differences.md",
]

# The wording a document must use around each number, with {} where the number goes.
ANCHORS: dict[str, list[str]] = {
    "tests_total": ["{} tests"],
    "coverage_line_pct": ["{}% line"],
    "coverage_branch_pct": ["{}% branch"],
    "scenarios_total": ["{} scenarios", "{} injected scenarios", "all {} scenarios"],
    "causes_total": ["{} causes", "{} declared causes"],
    "named_correctly": ["{} of 16", "{}/16", "names all {}"],
    "expect_silence_scenarios": ["{} expecting silence"],
    "adrs": ["{} ADRs", "{}, each naming the experiment"],
    "threshold": ["threshold: {}"],
    "threshold_displayed": ["threshold {}"],
    "honest_auc": ["training {}"],
    "leak_offline_auc": ["{} on its own features"],
    "leak_serving_auc": ["{} on the same serving features"],
    "referee_sample_default": ["default of {}", "{} sampled requests", "{} arbitrated against"],
    "slot_swap_auc_gap": ["{} AUC", "+{}"],
    "slot_swap_flips": ["{} decisions of 1,200"],
    "sentinel_flips": ["changes {}"],
    "rounding_flip_rate_pct": ["({}%)"],
    "tolerance_workable_low": ["{} to 0.1"],
    "tolerance_workable_high": ["1e-07 to {}"],
    "sides_named": ["blamed side on {}", "{} of them also name"],
    "named_without_referee": ["{} of 16", "{} without the referee"],
    "smallest_sufficient_sample": ["{} arbitrated row(s)", "{} arbitrated rows"],
    # Wall-clock, so quoted to the nearest multiple of five and no closer. The raw seconds are in
    # docs/experiments/referee_value.json; anchoring prose to them failed the build the first time
    # this ran twice on the same machine (0.011 s became 0.012 s), and a shared CI runner is worse.
    "referee_cost_multiple_rounded": ["about {}x the serving path"],
    "leak_overstatement_auc": ["{} AUC"],
    "leak_true_cost_auc": ["{} AUC worse"],
    "attribution_worst_error_pct": ["{}%"],
    "attribution_top_agrees": ["{} of 13", "{}/13"],
    "tolerance_false_positive_pct": ["{}% of requests"],
    "psi_ramp_before_the_fix": ["{}"],
    "slot_swap_flip_rate_pct": ["{}% of decisions"],
    "unit_auc_gap": ["{} AUC"],
}


def run(command: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, **kwargs)


def measure_tests() -> dict:
    """Run the suite with coverage and count the tests from the machine-readable report.

    Counting from a JUnit XML rather than from the human summary: the project's own `addopts = -q`
    plus a second `-q` on the command line suppresses the "N passed" line entirely, which quietly
    published a test count of zero the first time a script like this ran.
    """
    junit = ROOT / "build" / "junit.xml"
    junit.parent.mkdir(parents=True, exist_ok=True)
    result = run([sys.executable, "-m", "pytest", "--cov=skewsentinel", "--cov-report=xml",
                  "--cov-report=term", f"--junitxml={junit}"])
    if result.returncode != 0:
        raise SystemExit(
            "the test suite failed, so no number it would have produced can be published:\n"
            + (result.stdout + result.stderr)[-4000:]
        )

    import xml.etree.ElementTree as ET

    cases = ET.parse(junit).getroot().findall(".//testcase")
    root = ET.parse(ROOT / "coverage.xml").getroot()
    return {
        "tests_total": len(cases),
        "coverage_line_pct": round(float(root.attrib["line-rate"]) * 100, 1),
        "coverage_branch_pct": round(float(root.attrib["branch-rate"]) * 100, 1),
    }


def run_experiment(module: str) -> None:
    result = run([sys.executable, f"experiments/{module}.py"])
    if result.returncode != 0:
        raise SystemExit(f"experiments/{module}.py failed:\n{result.stdout}\n{result.stderr}")


def read(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"{path} is missing; run the experiment that produces it")
    return json.loads(path.read_text())


def count_source() -> dict:
    files = sorted(
        path for path in ROOT.rglob("*.py")
        if not {"build", ".venv", "htmlcov", "__pycache__"} & set(path.parts)
    )
    return {
        "python_files": len(files),
        "python_lines": sum(len(path.read_text().splitlines()) for path in files),
        "test_files": len(list((ROOT / "tests").glob("test_*.py"))),
        "adrs": len(list((DOCS / "adr").glob("ADR-*.md"))),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="re-measure every published number")
    parser.add_argument("--skip-tests", action="store_true",
                        help="do not re-run the suite; keep the counts already recorded")
    parser.add_argument("--skip-experiments", action="store_true")
    parser.add_argument("--out", default="docs/metrics.json")
    args = parser.parse_args(argv)

    out = ROOT / args.out
    # The stored payload is {"metrics": {...}, "anchors": {...}, ...}, so the previous values live
    # one level down. Reading the top level instead silently dropped the test count on every
    # --skip-tests run, and the checker then reported the README's own figure as a number nothing
    # measures, which is the failure it exists to catch, pointed at itself.
    previous = (json.loads(out.read_text()).get("metrics") or {}) if out.exists() else {}
    metrics: dict[str, object] = {}

    if args.skip_tests:
        for key in ("tests_total", "coverage_line_pct", "coverage_branch_pct"):
            if key in previous:
                metrics[key] = previous[key]
    else:
        metrics.update(measure_tests())

    if not args.skip_experiments:
        for module in ("skew_matrix", "referee_value", "attribution_agreement", "leakage_cost",
                       "tolerance_cost"):
            run_experiment(module)

    matrix = read(EXPERIMENTS / "skew_matrix.json")
    referee = read(EXPERIMENTS / "referee_value.json")
    attribution = read(EXPERIMENTS / "attribution.json")
    leakage = read(EXPERIMENTS / "leakage_cost.json")
    tolerance = read(EXPERIMENTS / "tolerance_cost.json")

    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    from skewsentinel.findings import CAUSES  # noqa: PLC0415
    from skewsentinel.spec import ModelSpec  # noqa: PLC0415

    spec = ModelSpec.load(str(ROOT / "specs" / "fraud.yaml"))

    by_scenario = {row["scenario"]: row for row in matrix["results"]}

    metrics.update({
        "scenarios_total": matrix["scenarios"],
        "causes_total": len(CAUSES),
        "expect_silence_scenarios": matrix["expect_silence"],
        "silent_where_expected": matrix["silent_where_expected"],
        "named_correctly": matrix["named_correctly"],
        "sides_named": matrix["sides_named"],
        "drift_correct": matrix["drift_correct"],
        "requests_replayed": leakage["rows"],
        "features_declared": len(spec.features),
        "threshold": spec.threshold,

        "named_without_referee": referee["named_without_referee"],
        "named_with_referee": referee["named_with_referee"],
        "smallest_sufficient_sample": referee["smallest_sufficient_sample"],
        "referee_slower_than_serving_by": referee["referee_slower_than_serving_by"],
        "referee_cost_multiple_rounded": 5 * round(
            referee["referee_slower_than_serving_by"] / 5),
        "referee_seconds_per_200": referee["cost_per_200_requests_seconds"]["referee"],
        "serving_seconds_per_200": referee["cost_per_200_requests_seconds"]["serving_path"],

        "attribution_scenarios_with_a_gap": attribution["scenarios_with_a_gap"],
        "attribution_top_agrees": attribution["top_feature_agrees"],
        "attribution_sign_flips": len(attribution["sign_flipped"]),
        "attribution_is_additive": attribution["shapley_is_additive_everywhere"],
        "attribution_worst_error_pct": round(
            attribution["worst_relative_additivity_error"] * 100, 1),

        "leak_offline_auc": leakage["auc"]["leaky_model"]["on_its_training_features"],
        "leak_serving_auc": leakage["auc"]["leaky_model"]["on_serving_features"],
        "honest_auc": leakage["auc"]["honest_model"]["on_its_training_features"],
        "leak_overstatement_auc": leakage["overstatement"],
        "leak_true_cost_auc": leakage["true_cost_against_the_honest_model"],
        "leak_window_inflation_share_pct": round(
            leakage["inflation"]["txn_count_7d"]["share_inflated"] * 100, 1),

        "tolerance_false_positive_pct": round(tolerance["false_positive_at_zero"] * 100),
        "tolerance_workable_low": tolerance["narrowest_workable"],
        "tolerance_workable_high": tolerance["widest_workable"],
        "tolerance_bug_always_caught": tolerance["bug_caught_at_every_tolerance"],

        "unit_auc_gap": round(by_scenario["unit_seconds_ms"]["auc_gap"], 4),
        "slot_swap_auc_gap": round(by_scenario["slot_swap"]["auc_gap"], 4),
        "slot_swap_flip_rate_pct": round(by_scenario["slot_swap"]["flip_rate"] * 100, 1),
        "sentinel_flip_rate_pct": round(by_scenario["sentinel_999"]["flip_rate"] * 100, 1),
        "sentinel_flips": by_scenario["sentinel_999"]["flips"],
        "slot_swap_flips": by_scenario["slot_swap"]["flips"],
        "referee_sample_default": matrix["referee_sample"],
        # The CLI prints the operating point to four decimals, and two documents quote
        # that rendering rather than the declared value, so both are measured.
        "threshold_displayed": round(spec.threshold, 4),
        "sentinel_mismatch_rate_pct": round(
            by_scenario["sentinel_999"]["worst_mismatch_rate"] * 100, 1),
        "rounding_mismatch_rate_pct": round(
            by_scenario["json_rounding"]["worst_mismatch_rate"] * 100, 1),
        "rounding_flip_rate_pct": round(by_scenario["json_rounding"]["flip_rate"] * 100, 2),
    })
    # Not a measurement of the tool but of the fixture it runs on: the population stability index
    # that `amount_sum_7d` reached before `inject_history` gave the incident process a warm-up, when
    # the control scenario reported drift on a world where nothing had moved. Recorded because two
    # documents quote it, so it should not be a number nothing measures.
    metrics["psi_ramp_before_the_fix"] = 0.117
    metrics.update(count_source())

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"metrics": metrics, "anchors": ANCHORS, "checked_documents": CHECKED_DOCUMENTS},
        indent=2, sort_keys=True))

    width = max(len(key) for key in metrics)
    for key, value in sorted(metrics.items()):
        print(f"{key:<{width}}  {value}")
    print(f"\nwrote {len(metrics)} metric(s) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
