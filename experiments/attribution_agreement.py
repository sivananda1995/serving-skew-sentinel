"""How far the cheap attribution drifts from the exact one, measured on every scenario.

One at a time is what almost every parity tool does: swap one feature from the serving
vector into the training vector, rescore, call the difference that feature's contribution.
It costs one pass per feature. Shapley values cost 2**k subsets and are additive by
construction, meaning the parts sum exactly to the whole score gap.

The question this experiment answers is whether the difference matters, and the answer is
that it depends on the scenario in a way worth knowing. When the moved features act
independently the two methods agree to four decimal places and the cheap one is fine. When
they interact, which is exactly what a feature slot swap is, the cheap method can get the
*sign of the whole incident* backwards and name the wrong feature as the culprit.

Three numbers per scenario:

* additivity error, how far the one-at-a-time parts are from the measured whole. Shapley's
  is zero by construction, so this is a property of the cheap method alone.
* whether the two methods name the same top feature, which is what a human acts on.
* the largest per-feature disagreement, in score units.

Run: python experiments/attribution_agreement.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skews import SCENARIOS, build_case, fit_model, world  # noqa: E402
from skewsentinel import ModelSpec, attribute, replay  # noqa: E402
from skewsentinel.errors import AttributionError  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="docs/experiments/attribution.json")
    parser.add_argument("--sample", type=int, default=300)
    args = parser.parse_args(argv)

    spec = ModelSpec.load("specs/fraud.yaml")
    store, requests = world()
    model, _, _ = fit_model(store, requests, spec)

    rows = []
    for slug, scenario in SCENARIOS.items():
        _, stream, use_spec = build_case(slug, store, requests, spec)
        paired = replay(store, stream, use_spec, offline_config=scenario.offline,
                        online_config=scenario.online)
        try:
            result = attribute(model, paired, sample=args.sample)
        except AttributionError as exc:
            rows.append({"scenario": slug, "refused": str(exc)})
            continue
        if not result.features:
            rows.append({"scenario": slug, "features_moved": 0, "skipped": "no gap"})
            continue
        worst = max(
            (abs(result.one_at_a_time.get(name, 0.0) - result.shapley.get(name, 0.0))
             for name in result.features),
            default=0.0,
        )
        rows.append({
            "scenario": slug,
            "features_moved": len(result.features),
            "mean_total_delta": result.mean_total_delta,
            "shapley_sum": result.shapley_sum,
            "one_at_a_time_sum": result.one_at_a_time_sum,
            "additivity_error": result.additivity_error,
            "relative_additivity_error": (
                result.additivity_error / max(abs(result.mean_total_delta), 1e-12)),
            "shapley_top": result.shapley_top,
            "one_at_a_time_top": result.oat_top,
            "top_agrees": result.top_agrees,
            "worst_feature_disagreement": worst,
            "sign_flipped": (result.mean_total_delta != 0
                             and (result.one_at_a_time_sum > 0) != (result.mean_total_delta > 0)),
        })

    scored = [row for row in rows if "additivity_error" in row]
    payload = {
        "sample": args.sample,
        "scenarios_with_a_gap": len(scored),
        "top_feature_agrees": sum(1 for row in scored if row["top_agrees"]),
        "sign_flipped": sorted(row["scenario"] for row in scored if row["sign_flipped"]),
        "worst_relative_additivity_error": max(
            (row["relative_additivity_error"] for row in scored), default=0.0),
        "shapley_is_additive_everywhere": all(
            abs(row["shapley_sum"] - row["mean_total_delta"]) < 1e-9 for row in scored),
        "results": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True))

    header = f"{'scenario':24} {'moved':>5} {'add. error':>11} {'rel':>7} {'top agrees':>10}"
    print(header)
    for row in scored:
        print(f"{row['scenario']:24} {row['features_moved']:>5} "
              f"{row['additivity_error']:>11.6f} "
              f"{row['relative_additivity_error']:>6.1%} "
              f"{'yes' if row['top_agrees'] else 'NO':>10}")
    print()
    print(f"exact Shapley sums to the whole gap in every scenario: "
          f"{payload['shapley_is_additive_everywhere']}")
    print(f"the two methods name the same top feature in "
          f"{payload['top_feature_agrees']}/{len(scored)} scenarios")
    print(f"one at a time gets the sign of the whole gap wrong in: "
          f"{', '.join(payload['sign_flipped']) or 'none'}")
    print(f"worst relative additivity error: "
          f"{payload['worst_relative_additivity_error']:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
