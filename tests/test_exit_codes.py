"""The exit code is the interface, so it is tested through the installed command, repeatedly.

This file exists because of a bug in the previous project in this series. Every unit test passed,
the CLI printed the right verdict, and the installed command still exited 134 on roughly half of
runs: a native dependency aborted during interpreter shutdown, after the code had been decided and
printed.
A test that calls `main()` in-process cannot see that. Only running the real command and reading
its real exit status can, and only running it more than once can see an intermittent failure.

So: the documented codes, asserted through `subprocess`, three times each.

    0  nothing blocking
    1  a blocking finding
    2  the invocation was wrong
    3  a side could not be built
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
#: Enough repeats to catch a coin-flip failure at interpreter shutdown, few enough to stay quick.
REPEATS = 3


def _run(arguments: list[str]) -> subprocess.CompletedProcess:
    command = ([shutil.which("sentinel")] if shutil.which("sentinel")
               else [sys.executable, "-m", "skewsentinel.cli"])
    return subprocess.run(command + arguments, cwd=ROOT, capture_output=True, text=True,
                          timeout=600, check=False)


CASES = [
    (["audit", "--scenario", "clean"], 0, "verdict:  parity"),
    (["audit", "--scenario", "float32_serving"], 0, "verdict:  parity"),
    (["audit", "--scenario", "unit_seconds_ms"], 1, "unit_mismatch"),
    (["audit", "--scenario", "slot_swap"], 1, "feature_slot_swap"),
    (["audit", "--scenario", "unit_seconds_ms", "--fail-on", "none"], 0, "unit_mismatch"),
    (["audit", "--scenario", "not_a_scenario"], 2, ""),
    (["audit", "--spec", "specs/absent.yaml"], 2, ""),
    (["parity", "--scenario", "clean"], 0, "feature"),
    (["arbitrate", "--scenario", "short_window"], 0, "deviating side"),
    (["explain", "--scenario", "slot_swap"], 0, "exact shapley"),
]


@pytest.mark.parametrize(("arguments", "code", "expected"), CASES,
                         ids=[" ".join(case[0][:3]) for case in CASES])
def test_the_installed_command_returns_the_documented_code_every_time(arguments, code, expected):
    for attempt in range(REPEATS):
        finished = _run(arguments)
        assert finished.returncode == code, (
            f"attempt {attempt + 1} of {REPEATS} for {' '.join(arguments)} exited "
            f"{finished.returncode}, expected {code}\nstdout:\n{finished.stdout}\n"
            f"stderr:\n{finished.stderr}"
        )
        if expected:
            assert expected in finished.stdout


def test_a_usage_error_writes_to_stderr_and_leaves_stdout_clean():
    """A CI job that pipes stdout into a comment should not receive an error message in it."""
    finished = _run(["audit", "--scenario", "not_a_scenario"])
    assert finished.returncode == 2
    assert finished.stdout == ""
    assert "unknown scenario" in finished.stderr


def test_the_gate_choice_changes_the_code_and_not_the_output():
    """`--fail-on` decides what fails the build; it must not decide what gets reported."""
    lenient = _run(["audit", "--scenario", "json_rounding", "--fail-on", "none"])
    strict = _run(["audit", "--scenario", "json_rounding", "--fail-on", "warning"])
    assert (lenient.returncode, strict.returncode) == (0, 1)
    assert lenient.stdout.splitlines()[3:] == strict.stdout.splitlines()[3:], (
        "the two runs should report the same findings and differ only in exit status"
    )


def test_an_unknown_flag_is_argparse_two_rather_than_a_traceback():
    finished = _run(["audit", "--not-a-flag"])
    assert finished.returncode == 2
    assert "Traceback" not in finished.stderr


def test_the_version_flag_exits_zero():
    finished = _run(["--version"])
    assert finished.returncode == 0
    assert "skewsentinel" in finished.stdout
