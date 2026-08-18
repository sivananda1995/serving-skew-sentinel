"""What the third implementation buys, and what it costs.

The referee is the expensive part of this tool: a full scan of the event log per request,
roughly two orders of magnitude slower than either production path. Spending that has to be
justified by something parity cannot do, and it is.

Two scenarios in `skews/` produce *identical paired evidence* and have opposite fixes. A
training set whose window reaches past the decision instant and a serving window that is too
short both show the same thing: several window aggregates, systematically lower at serving,
with a variable ratio. One is fixed by reverting a feature job and retraining. The other is
fixed by changing a literal in the service. A paired comparison cannot tell them apart,
because it only knows the two disagree.

So this run does three things.

It replays every scenario twice, once with arbitration and once without, and counts how many
causes the tool can name in each mode. That is the value.

It times the referee against the two production paths, so the cost is a number rather than an
adjective. And it sweeps the sample size to find how few arbitrated rows are enough to name
the deviating side, because the whole thing is affordable only if the answer is small.

Run: python experiments/referee_value.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from skews import SCENARIOS, build_case, fit_model, world  # noqa: E402
from skewsentinel import ModelSpec, audit  # noqa: E402
from skewsentinel.offline import build_training_frame  # noqa: E402
from skewsentinel.online import serve_many  # noqa: E402
from skewsentinel.referee import arbitrate  # noqa: E402

CONFUSABLE = ("time_travel_leak", "short_window")
#: Timing repeats. The reported cost is the minimum; see the note where it is measured.
REPEATS = 5
SAMPLES = (10, 25, 50, 100, 200, 400)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="docs/experiments/referee_value.json")
    args = parser.parse_args(argv)

    spec = ModelSpec.load("specs/fraud.yaml")
    store, requests = world()
    model, labels, _ = fit_model(store, requests, spec)

    # 1. With and without arbitration, every scenario.
    modes = []
    for slug, scenario in SCENARIOS.items():
        _, stream, use_spec = build_case(slug, store, requests, spec)
        row = {"scenario": slug, "expected": sorted(set(scenario.expected))}
        for label, sample in (("without_referee", None), ("with_referee", 200)):
            result = audit(store, stream, use_spec, model,
                           offline_config=scenario.offline, online_config=scenario.online,
                           labels=labels, referee_sample=sample, drift=False)
            payload = result.to_json()
            found = sorted({finding["cause"] for finding in payload["findings"]})
            row[label] = {
                "found": found,
                "correct": found == row["expected"],
                "sides_named": sorted({finding["blamed_side"]
                                       for finding in payload["findings"]
                                       if finding.get("blamed_side")}),
            }
        modes.append(row)

    # 2. What each path costs for the same work.
    #
    # Best of REPEATS rather than a single shot, and reported as the minimum. The serving path takes
    # about ten milliseconds for 200 requests, so scheduler noise of one millisecond moves it by 10%
    # and moved the published ratio from 21.6 to 15.0 between two runs on the same idle machine. The
    # minimum is the least noisy estimator of the work itself, because interference only ever adds
    # time. The spread is reported next to it so the noise is visible rather than hidden.
    sample = requests.head(200)

    def best_of(work) -> tuple[float, float]:
        timings = []
        for _ in range(REPEATS):
            started = time.perf_counter()
            work()
            timings.append(time.perf_counter() - started)
        return min(timings), max(timings) - min(timings)

    batch_seconds, batch_spread = best_of(lambda: build_training_frame(store, sample))
    serving_seconds, serving_spread = best_of(
        lambda: pd.DataFrame(serve_many(store, sample.to_dict("records"))))
    referee_seconds, referee_spread = best_of(
        lambda: arbitrate(store, sample, spec, sample=None))

    # 3. How few arbitrated rows are enough.
    sweep = []
    for size in SAMPLES:
        entry: dict = {"sample": size}
        for slug in CONFUSABLE:
            scenario = SCENARIOS[slug]
            _, stream, use_spec = build_case(slug, store, requests, spec)
            result = audit(store, stream, use_spec, model,
                           offline_config=scenario.offline, online_config=scenario.online,
                           labels=labels, referee_sample=size, drift=False)
            payload = result.to_json()
            found = sorted({finding["cause"] for finding in payload["findings"]})
            entry[slug] = {
                "found": found,
                "correct": found == sorted(set(scenario.expected)),
            }
        entry["both_correct"] = all(entry[slug]["correct"] for slug in CONFUSABLE)
        sweep.append(entry)

    without = sum(1 for row in modes if row["without_referee"]["correct"])
    with_referee = sum(1 for row in modes if row["with_referee"]["correct"])
    enough = next((entry["sample"] for entry in sweep if entry["both_correct"]), None)

    payload = {
        "scenarios": len(modes),
        "named_without_referee": without,
        "named_with_referee": with_referee,
        "confusable_pair": list(CONFUSABLE),
        "smallest_sufficient_sample": enough,
        "cost_per_200_requests_seconds": {
            "batch_path": round(batch_seconds, 4),
            "serving_path": round(serving_seconds, 4),
            "referee": round(referee_seconds, 4),
        },
        "cost_spread_seconds": {
            "batch_path": round(batch_spread, 4),
            "serving_path": round(serving_spread, 4),
            "referee": round(referee_spread, 4),
        },
        "timing_repeats": REPEATS,
        "referee_slower_than_serving_by": round(referee_seconds / max(serving_seconds, 1e-9), 1),
        "modes": modes,
        "sample_sweep": sweep,
        "samples": list(SAMPLES),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True))

    print(f"{'scenario':24} {'without referee':26} {'with referee':26}")
    for row in modes:
        left = ", ".join(row["without_referee"]["found"]) or "nothing"
        right = ", ".join(row["with_referee"]["found"]) or "nothing"
        print(f"{row['scenario']:24} {left:26} {right:26}")
    print()
    print(f"named as declared: {without}/{len(modes)} without the referee, "
          f"{with_referee}/{len(modes)} with it")
    print(f"the confusable pair {' and '.join(CONFUSABLE)} needs "
          f"{enough} arbitrated row(s) to separate")
    print(f"cost for 200 requests: batch {batch_seconds:.3f}s, serving "
          f"{serving_seconds:.3f}s, referee {referee_seconds:.3f}s "
          f"({payload['referee_slower_than_serving_by']}x the serving path)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
