"""A third implementation, written to be obviously correct rather than fast.

Parity between two pipelines has a hole in it. When they disagree, the comparison proves one of them
is wrong and says nothing about which. That is not a detail: a window aggregate that comes out
smaller at serving time is either a training set that saw the future or a serving window that is too
short, and the fixes are opposite. Revert the feature job, or fix the service. A tool that cannot
tell them apart hands the question back to the person who asked it.

So this module implements the declared semantics from `spec.Semantics` once, in the dullest way
available: filter the raw event log with a boolean mask, sum the column, do the arithmetic. It
shares
no code with the batch path and no code with the serving path, it is roughly two orders of magnitude
slower than either, and it is never in the request path. Its only job is to be so simple that a
reviewer can read it and agree it matches the spec, so that when the three vectors are compared the
tool can say which of the two production paths deviated.

The cost is real and worth stating: the referee is a full scan per request, so it is run over a
sample
rather than the whole replay by default. `--referee-sample` controls it, and the report prints the
sample size next to the verdict, because an arbitration over 40 rows deserves less confidence than
one over 4,000.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .spec import ModelSpec, Semantics
from .store import DAY, Store


def arbitrate_one(store: Store, request: dict, semantics: Semantics) -> dict:
    """The declared features for one request, computed from the raw event log by brute force."""
    entity_id = int(request["entity_id"])
    instant = int(request["decision_ts"])
    window_seconds = semantics.window_days * DAY

    events = store.events
    mine = events[events["entity_id"] == entity_id]
    if semantics.as_of:
        low, high = instant - window_seconds, instant
    else:
        low, high = instant - window_seconds, instant + window_seconds
    inside = mine[(mine["event_ts"] >= low) & (mine["event_ts"] < high)]

    earlier = mine[mine["event_ts"] < instant]
    if len(earlier):
        since = instant - int(earlier["event_ts"].max())
    else:
        since = semantics.no_history_seconds
    if semantics.time_unit == "milliseconds":
        since = since * 1000

    amount = int(request["amount_minor"])
    if semantics.clip_amount_to is not None:
        amount = min(amount, semantics.clip_amount_to)

    account = store.account(entity_id)
    device = account["device_score"]
    if device is None:
        device = semantics.missing_device_score

    risk = store.risk_of(str(request["country"]))
    if risk is None:
        risk = semantics.unknown_country_risk

    return {
        "txn_count_7d": float(len(inside)),
        "amount_sum_7d": float(inside["amount_minor"].sum()) if len(inside) else 0.0,
        "amount_max_7d": float(inside["amount_minor"].max()) if len(inside) else 0.0,
        "seconds_since_last_txn": float(since),
        "amount_minor": float(amount),
        "country_risk": None if risk is None else float(risk),
        "account_age_days": float(max(0, (instant - account["opened_ts"]) // DAY)),
        "device_score": None if device is None else float(device),
        "merchant_category": str(request["merchant_category"]),
    }


def arbitrate(store: Store, requests: pd.DataFrame, spec: ModelSpec, *,
              sample: int | None = 200, seed: int = 20260818) -> pd.DataFrame:
    """The declared features for a sample of requests, with the request keys kept for pairing."""
    if sample is not None and sample < len(requests):
        rng = np.random.default_rng(seed)
        positions = np.sort(rng.choice(len(requests), size=sample, replace=False))
        chosen = requests.iloc[positions]
    else:
        chosen = requests

    rows = [arbitrate_one(store, row, spec.semantics) for row in chosen.to_dict("records")]
    frame = pd.DataFrame(rows)
    frame.insert(0, "request_id", chosen["request_id"].to_numpy())
    frame.insert(1, spec.entity_key, chosen[spec.entity_key].to_numpy())
    frame.insert(2, spec.time_key, chosen[spec.time_key].to_numpy())
    return frame.reset_index(drop=True)


def blame(offline: pd.DataFrame, online: pd.DataFrame, judged: pd.DataFrame,
          spec: ModelSpec) -> dict[str, dict]:
    """For each feature, which of the two production paths deviates from the declared semantics.

    Returns one entry per feature with the share of sampled rows on which each side agrees with the
    referee. The verdict is deliberately a share rather than a boolean: a path that matches the spec
    on 98% of rows and deviates on 2% is a different story from one that deviates on all of them,
    and
    collapsing that to "wrong" would lose the distinction between a stale cache and a unit bug.
    """
    keyed_offline = offline.set_index("request_id")
    keyed_online = online.set_index("request_id")
    verdicts: dict[str, dict] = {}

    for feature in spec.features:
        name = feature.name
        left = keyed_offline.loc[judged["request_id"], name].to_numpy()
        right = keyed_online.loc[judged["request_id"], name].to_numpy()
        truth = judged[name].to_numpy()
        rows = len(truth)
        offline_ok = sum(feature.agrees(truth[i], left[i]) for i in range(rows))
        online_ok = sum(feature.agrees(truth[i], right[i]) for i in range(rows))
        offline_share = offline_ok / rows if rows else 1.0
        online_share = online_ok / rows if rows else 1.0

        if offline_share >= 0.999 and online_share >= 0.999:
            side = "neither"
        elif online_share < offline_share:
            side = "serving"
        elif offline_share < online_share:
            side = "training"
        else:
            side = "both"

        verdicts[name] = {
            "rows_arbitrated": rows,
            "training_matches_spec": round(offline_share, 4),
            "serving_matches_spec": round(online_share, 4),
            "deviating_side": side,
        }
    return verdicts
