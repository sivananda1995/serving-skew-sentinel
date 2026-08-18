"""What a leaky training set promises, and what serving actually delivers.

This is the experiment that makes point-in-time correctness a number instead of a lecture.

A window aggregate written as a plain group-by over the event table includes events that had not
happened at the decision instant. Nothing complains. The training set looks richer, the offline
metric
improves, and the model is fitted on a feature that cannot be reproduced at serving time. The
damage is
invisible in every offline report, because every offline report is computed from the same leaky
features.

So the run trains two models on the same requests and the same labels, differing only in the
as-of flag,
and then evaluates each one twice: once on the features it was trained on, and once on the
honest
features a serving path can actually produce. Four numbers, and the gap between two of them is
the lie.

The honest model is the control, and it matters: if the honest model also lost accuracy between
its
training features and serving features, the gap would be measuring something other than the
leak.

Run: python experiments/leakage_cost.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from skews import world  # noqa: E402
from skewsentinel import ModelSpec, OfflineConfig, build_training_frame, train  # noqa: E402
from skewsentinel.model import auc  # noqa: E402
from skewsentinel.online import OnlineConfig, serve_many  # noqa: E402
from skewsentinel.store import label_requests  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="docs/experiments/leakage_cost.json")
    args = parser.parse_args(argv)

    spec = ModelSpec.load("specs/fraud.yaml")
    store, requests = world()

    honest = build_training_frame(store, requests, OfflineConfig(as_of=True))
    leaky = build_training_frame(store, requests, OfflineConfig(as_of=False))
    # One label vector, generated from the honest features, used for every fit and every
    # evaluation.
    # Labelling from the leaky features instead would make the leak look free.
    labels = label_requests(honest)

    served = pd.DataFrame(serve_many(store, requests.to_dict("records"), OnlineConfig()))

    honest_model = train(honest, labels, spec)
    leaky_model = train(leaky, labels, spec)

    def evaluate(model, frame) -> float:
        return round(auc(labels, model.score(frame).probability), 4)

    table = {
        "honest_model": {
            "on_its_training_features": evaluate(honest_model, honest),
            "on_serving_features": evaluate(honest_model, served),
        },
        "leaky_model": {
            "on_its_training_features": evaluate(leaky_model, leaky),
            "on_serving_features": evaluate(leaky_model, served),
        },
    }

    leaky_promise = table["leaky_model"]["on_its_training_features"]
    leaky_reality = table["leaky_model"]["on_serving_features"]
    honest_reality = table["honest_model"]["on_serving_features"]

    # How much bigger the leaked aggregates are, which is the mechanism behind the numbers
    # above.
    inflation = {}
    for name in ("txn_count_7d", "amount_sum_7d", "amount_max_7d"):
        honest_values = honest[name].to_numpy(float)
        leaky_values = leaky[name].to_numpy(float)
        moved = leaky_values != honest_values
        inflation[name] = {
            "rows_inflated": int(moved.sum()),
            "share_inflated": round(float(moved.mean()), 4),
            "mean_honest": round(float(honest_values.mean()), 2),
            "mean_leaky": round(float(leaky_values.mean()), 2),
            "mean_ratio": round(float(leaky_values.mean() / max(honest_values.mean(), 1e-9)), 4),
        }

    payload = {
        "rows": int(len(requests)),
        "auc": table,
        "overstatement": round(leaky_promise - leaky_reality, 4),
        "true_cost_against_the_honest_model": round(honest_reality - leaky_reality, 4),
        "honest_model_offline_to_serving_gap": round(
            table["honest_model"]["on_its_training_features"] - honest_reality, 4),
        "inflation": inflation,
        "threshold_honest": round(honest_model.threshold, 6),
        "threshold_leaky": round(leaky_model.threshold, 6),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True))

    print(f"{'model':14} {'AUC on its own features':>24} {'AUC on serving features':>24}")
    for name, values in table.items():
        print(f"{name:14} {values['on_its_training_features']:>24} "
              f"{values['on_serving_features']:>24}")
    print()
    print(f"the leaky model's offline number overstates what serving delivers by "
          f"{payload['overstatement']:+.4f} AUC")
    print(f"against the honest model on the same serving features it is "
          f"{payload['true_cost_against_the_honest_model']:+.4f} AUC worse")
    print(f"the honest model loses {payload['honest_model_offline_to_serving_gap']:+.4f} between "
          "its own features and serving, which is the control")
    print()
    for name, values in inflation.items():
        print(f"{name:16} inflated on {values['share_inflated'] * 100:5.1f}% of rows, "
              f"mean {values['mean_honest']} -> {values['mean_leaky']} "
              f"({values['mean_ratio']}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
