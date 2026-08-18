"""Every injected skew, what the tool said, and what it cost. The flagship table.

An honest description of a skew detector is not "it finds training and serving skew". It is a table:
these mechanisms, named this specifically, at this cost in decisions, with these blind spots.
Anything
less specific is a slogan.

Each of the scenarios in `skews/` is replayed against the same fitted model. The run records
what
the tool named, which side the referee blamed, how many decisions changed, and what happened to
AUC.
Three columns matter more than the headline.

**Cause named** is the claim. It has to be the mechanism, not a feature name, because the
mechanism is
what decides who fixes it.

**Deviating side** is the column most tools cannot fill in at all. Parity proves the two paths
differ
and cannot say which is wrong; two of these scenarios produce byte-identical paired evidence and
opposite fixes.

**Decisions changed** is the severity. Two scenarios here differ on more than 90% of requests
and change
no decisions, and two differ on under 10% and change thousands of basis points. A tool that
ranked by
divergence would have those backwards.

Run: python experiments/skew_matrix.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skews import SCENARIOS, build_case, fit_model, world  # noqa: E402
from skewsentinel import ModelSpec, audit  # noqa: E402


def run(referee_sample: int = 200) -> dict:
    spec = ModelSpec.load("specs/fraud.yaml")
    store, requests = world()
    model, labels, _ = fit_model(store, requests, spec)

    rows = []
    for slug, scenario in SCENARIOS.items():
        _, stream, use_spec = build_case(slug, store, requests, spec)
        result = audit(store, stream, use_spec, model,
                       offline_config=scenario.offline, online_config=scenario.online,
                       labels=labels, referee_sample=referee_sample)
        payload = result.to_json()
        found = tuple(sorted({finding["cause"] for finding in payload["findings"]}))
        expected = tuple(sorted(set(scenario.expected)))
        sides = sorted({finding["blamed_side"] for finding in payload["findings"]
                        if finding.get("blamed_side") not in (None, "neither")})
        worst = max((item["mismatch_rate"] for item in payload["parity"]), default=0.0)
        rows.append({
            "scenario": slug,
            "title": scenario.title,
            "story": scenario.story,
            "expected": list(expected),
            "found": list(found),
            "correct": found == expected,
            "severity": sorted({f["severity"] for f in payload["findings"]}) or ["none"],
            "deviating_side": sides[0] if len(sides) == 1 else (sides or ["n/a"])[0],
            "features_disagreeing": sum(1 for item in payload["parity"] if item["mismatches"]),
            "worst_mismatch_rate": round(worst, 6),
            "flips": payload["impact"]["flips"],
            "flip_rate": payload["impact"]["flip_rate"],
            "auc_training_features": payload["impact"]["offline_auc"],
            "auc_serving_features": payload["impact"]["online_auc"],
            "auc_gap": payload["impact"]["auc_gap"],
            "drift_quadrant": payload["discriminator"]["quadrant"],
            "expect_drift": scenario.expect_drift,
            "drift_correct": payload["discriminator"]["drift"] == scenario.expect_drift,
            "attribution_top": (payload["attribution"] or {}).get("shapley_top"),
            "elapsed_ms": payload["elapsed_ms"],
        })
    return {"referee_sample": referee_sample, "scenarios": len(rows), "results": rows}


def markdown(rows: list[dict]) -> str:
    lines = [
        "| skew | cause named | deviating side | features | worst mismatch | decisions changed |"
        " AUC gap |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        cause = ", ".join(f"`{name}`" for name in row["found"]) or "nothing (correct)"
        side = row["deviating_side"] if row["found"] else "n/a"
        gap = "n/a" if row["auc_gap"] is None else f"{row['auc_gap']:+.4f}"
        lines.append(
            f"| {row['title']} | {cause} | {side} | {row['features_disagreeing']} | "
            f"{row['worst_mismatch_rate'] * 100:.1f}% | {row['flips']} "
            f"({row['flip_rate'] * 100:.2f}%) | {gap} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="docs/experiments/skew_matrix.json")
    parser.add_argument("--markdown", default="docs/experiments/skew_matrix.md")
    parser.add_argument("--referee-sample", type=int, default=200)
    args = parser.parse_args(argv)

    payload = run(args.referee_sample)
    rows = payload["results"]
    payload["named_correctly"] = sum(1 for row in rows if row["correct"])
    payload["expect_silence"] = sum(1 for row in rows if not row["expected"])
    payload["silent_where_expected"] = sum(
        1 for row in rows if not row["expected"] and not row["found"])
    payload["drift_correct"] = sum(1 for row in rows if row["drift_correct"])
    payload["sides_named"] = sum(1 for row in rows
                                 if row["found"] and row["deviating_side"] in
                                 ("training", "serving", "both"))
    payload["differ_a_lot_but_change_nothing"] = sorted(
        row["scenario"] for row in rows
        if row["worst_mismatch_rate"] > 0.5 and row["flips"] == 0)
    payload["differ_a_little_but_change_a_lot"] = sorted(
        row["scenario"] for row in rows
        if 0 < row["worst_mismatch_rate"] < 0.15 and row["flip_rate"] >= 0.01)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    Path(args.markdown).write_text(markdown(rows))

    for row in rows:
        mark = "OK  " if row["correct"] else "MISS"
        print(f"{mark} {row['scenario']:26} {','.join(row['found']) or 'none':26} "
              f"side={row['deviating_side']:9} flips={row['flips']:>4} "
              f"({row['flip_rate'] * 100:5.2f}%)")
    print(f"\n{payload['named_correctly']}/{len(rows)} scenarios named exactly as declared")
    print(f"{payload['sides_named']} of them also named the deviating side")
    print(f"{payload['silent_where_expected']}/{payload['expect_silence']} expect-silence "
          "scenarios stayed silent")
    print(f"differ on most requests and change no decision: "
          f"{', '.join(payload['differ_a_lot_but_change_nothing']) or 'none'}")
    return 0 if payload["named_correctly"] == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
