#!/usr/bin/env bash
# The end-to-end demo, and the script the CI job runs.
#
# Every scenario below is replayed through the real offline and online implementations and judged by
# the real CLI, so the exit codes and the output quoted in the README are the ones the tool actually
# produces. Output is captured to build/demo/ so a screenshot or a video frame comes from a real run
# rather than a staged one.
#
# `set -e` is deliberately NOT used: several of these commands are supposed to exit non-zero, and the
# script asserts on the codes rather than dying on them.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="build/demo"
rm -rf "$OUT"
mkdir -p "$OUT"

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
fail=0
expect() { # expect <wanted> <got> <what>
  if [ "$1" != "$2" ]; then
    printf '  !! %s exited %s, expected %s\n' "$3" "$2" "$1"
    fail=1
  fi
}

say "1. The control. Both implementations agree, so the tool must say nothing."
sentinel audit --scenario clean --labels | tee "$OUT/clean.txt"
expect 0 "${PIPESTATUS[0]}" "audit on the control"

say "2. A unit error. One feature, a constant factor, and a quarter of the model's discrimination."
sentinel audit --scenario unit_seconds_ms --labels \
  --markdown "$OUT/unit.md" --html "$OUT/unit.html" --out "$OUT/unit.json" | tee "$OUT/unit.txt"
expect 1 "${PIPESTATUS[0]}" "audit on a unit mismatch"

say "3. Per-feature parity: the cheapest question, and the one every tool already answers."
sentinel parity --scenario unit_seconds_ms | tee "$OUT/parity.txt"
expect 0 "${PIPESTATUS[0]}" "parity"

say "4. The confusable pair. Same evidence from parity; the referee separates them."
sentinel audit --scenario time_travel_leak --labels | tee "$OUT/leak.txt"
expect 1 "${PIPESTATUS[0]}" "audit on a training-side leak"
sentinel audit --scenario short_window --labels | tee "$OUT/short.txt"
# Blocking on 4 changed decisions out of 1,200, which looks harsh and is not: a window declared as
# seven days and implemented as three is a wrong implementation, and today's flip count does not
# bound tomorrow's. Severity is a judgement about the cause, not only about the current damage.
expect 1 "${PIPESTATUS[0]}" "audit on a short serving window"

say "5. Without the referee, both collapse to the same unnamed verdict."
sentinel audit --scenario time_travel_leak --referee-sample 0 | tee "$OUT/no-referee.txt"
expect 1 "${PIPESTATUS[0]}" "audit without arbitration"

say "6. Which side deviates from the declared semantics, feature by feature."
sentinel arbitrate --scenario short_window | tee "$OUT/arbitrate.txt"
expect 0 "${PIPESTATUS[0]}" "arbitrate"

say "7. Attribution: exact Shapley against the cheap approximation, on the same gap."
sentinel explain --scenario slot_swap | tee "$OUT/explain.txt"
expect 0 "${PIPESTATUS[0]}" "explain"

say "8. Differs on 90% of requests and changes one decision. Not an incident, and the tool says so."
sentinel audit --scenario json_rounding --labels | tee "$OUT/rounding.txt"
expect 0 "${PIPESTATUS[0]}" "audit on a rounding difference"

say "9. Differs on 9% of requests and changes 106 decisions. The reverse, and it blocks."
sentinel audit --scenario sentinel_999 --labels \
  --html "$OUT/sentinel.html" --markdown "$OUT/sentinel.md" | tee "$OUT/sentinel.txt"
expect 1 "${PIPESTATUS[0]}" "audit on a sentinel value"

say "10. Skew or drift: the same population change, once with a defect and once without."
sentinel audit --scenario population_drift --labels | tee "$OUT/drift.txt"
expect 0 "${PIPESTATUS[0]}" "audit on drift alone"
sentinel audit --scenario drift_and_skew --labels --html "$OUT/both.html" | tee "$OUT/both.txt"
expect 1 "${PIPESTATUS[0]}" "audit on drift and skew together"

say "11. The gate a repository chooses. Same findings, different build outcome."
sentinel audit --scenario json_rounding --fail-on warning >/dev/null
expect 1 "$?" "audit with --fail-on warning"
sentinel audit --scenario json_rounding --fail-on blocking >/dev/null
expect 0 "$?" "audit with --fail-on blocking"

say "Done. Reports in $OUT:"
ls -1 "$OUT"

if [ "$fail" -ne 0 ]; then
  printf '\n\033[31mone or more commands exited with an unexpected code\033[0m\n'
  exit 1
fi
printf '\n\033[32mevery command exited with the code the README documents\033[0m\n'
