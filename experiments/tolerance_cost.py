"""What a tolerance costs in each direction, swept rather than asserted.

Every parity check needs a per-feature tolerance and every tolerance is a trade. Set it to
zero and a correct platform reports on almost every request, because float32 in a serving
runtime is a real difference. Set it too wide and a genuine bug slips under it.

Most tools ship one global epsilon and never mention the trade. This sweeps the tolerance on
the two score features across five orders of magnitude and, at each setting, replays two
scenarios: a correct platform that happens to use float32, and a serving path writing -999
in place of a missing value. One should be silent at every sane setting and the other should
be caught at every setting.

The output is the knee: the range of tolerances that are quiet on the correct platform and
still catch the bug. It is wide here, which is the reassuring result, and the width is worth
knowing because it says how much precision the number needs. Where the two curves cross is
where the spec has to choose, and this is the measurement that lets somebody choose on
purpose.

Run: python experiments/tolerance_cost.py
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skews import SCENARIOS, build_case, fit_model, world  # noqa: E402
from skewsentinel import ModelSpec, audit  # noqa: E402

TOLERANCES = (0.0, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
SWEPT = ("country_risk", "device_score")
CASES = ("float32_serving", "sentinel_999")


def retolerance(spec: ModelSpec, value: float) -> ModelSpec:
    features = tuple(
        replace(feature, tolerance=value) if feature.name in SWEPT else feature
        for feature in spec.features
    )
    return replace(spec, features=features)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="docs/experiments/tolerance_cost.json")
    args = parser.parse_args(argv)

    base = ModelSpec.load("specs/fraud.yaml")
    store, requests = world()
    model, labels, _ = fit_model(store, requests, base)

    rows = []
    for tolerance in TOLERANCES:
        spec = retolerance(base, tolerance)
        entry: dict = {"tolerance": tolerance}
        for slug in CASES:
            scenario = SCENARIOS[slug]
            _, stream, _ = build_case(slug, store, requests, spec)
            result = audit(store, stream, spec, model,
                           offline_config=scenario.offline, online_config=scenario.online,
                           labels=labels, referee_sample=100, drift=False)
            payload = result.to_json()
            worst = max((item["mismatch_rate"] for item in payload["parity"]), default=0.0)
            entry[slug] = {
                "findings": sorted({f["cause"] for f in payload["findings"]}),
                "verdict": payload["verdict"],
                "worst_mismatch_rate": round(worst, 6),
                "flips": payload["impact"]["flips"],
            }
        rows.append(entry)

    def quiet(entry: dict) -> bool:
        return not entry["float32_serving"]["findings"]

    def catches(entry: dict) -> bool:
        return "sentinel_value" in entry["sentinel_999"]["findings"]

    workable = [entry["tolerance"] for entry in rows if quiet(entry) and catches(entry)]
    payload = {
        "swept_features": list(SWEPT),
        "tolerances": list(TOLERANCES),
        "workable_range": workable,
        "narrowest_workable": min(workable) if workable else None,
        "widest_workable": max(workable) if workable else None,
        "false_positive_at_zero": rows[0]["float32_serving"]["worst_mismatch_rate"],
        "bug_caught_at_every_tolerance": all(catches(entry) for entry in rows),
        "results": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True))

    print(f"{'tolerance':>10}  {'correct platform (float32)':32}  {'real bug (-999 sentinel)':28}")
    for entry in rows:
        left = ", ".join(entry["float32_serving"]["findings"]) or "silent"
        right = ", ".join(entry["sentinel_999"]["findings"]) or "MISSED"
        flagged = f"{entry['float32_serving']['worst_mismatch_rate'] * 100:.0f}% of rows"
        print(f"{entry['tolerance']:>10.0e}  {left + ' (' + flagged + ')':32}  {right:28}")
    print()
    print(f"at tolerance 0 the correct platform is flagged on "
          f"{payload['false_positive_at_zero'] * 100:.0f}% of requests")
    print(f"the real bug is caught at every tolerance swept: "
          f"{payload['bug_caught_at_every_tolerance']}")
    print(f"tolerances that are quiet on the correct platform and still catch the bug: "
          f"{payload['narrowest_workable']:.0e} to {payload['widest_workable']:.0e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
