"""Send the same entities, at the same instants, through both pipelines.

This is the measurement that separates skew from drift, and it is the reason the rest of the tool
can
be specific. Drift is a statement about two *populations* at two different times: a distribution
moved. Skew is a statement about two *implementations* at one instant: given identical inputs, they
disagree. So skew is found by a paired comparison and drift is not, and a monitor that only compares
distributions will report a real skew as "no change" whenever both paths shift together, which is
exactly what a shared upstream bug does.

The pairing has to be exact for the comparison to mean anything: same entity, same decision instant,
same request payload, aligned row for row. Anything less and a difference could be a difference in
the inputs rather than in the code, which is the failure mode that makes most parity dashboards
unusable. So the alignment is asserted rather than assumed, and a mismatch is an error.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .errors import ReplayError
from .offline import OfflineConfig, build_training_frame
from .online import OnlineConfig, serve_many
from .spec import ModelSpec
from .store import Store


@dataclass
class Replay:
    """One matched pair of feature frames, plus the configuration that produced each."""

    requests: pd.DataFrame
    offline: pd.DataFrame
    online: pd.DataFrame
    offline_config: OfflineConfig
    online_config: OnlineConfig
    spec: ModelSpec
    notes: dict = field(default_factory=dict)

    @property
    def rows(self) -> int:
        return len(self.requests)

    def to_json(self) -> dict:
        return {
            "rows": self.rows,
            "features": list(self.spec.names),
            "offline_config": self.offline_config.to_json(),
            "online_config": self.online_config.to_json(),
            "notes": self.notes,
        }


def replay(store: Store, requests: pd.DataFrame, spec: ModelSpec, *,
           offline_config: OfflineConfig | None = None,
           online_config: OnlineConfig | None = None) -> Replay:
    """Build both feature frames for the same requests and check they are comparable."""
    offline_config = offline_config or OfflineConfig()
    online_config = online_config or OnlineConfig()

    if requests.empty:
        raise ReplayError("no requests to replay; a parity check over zero rows proves nothing")
    for column in (spec.entity_key, spec.time_key, "request_id"):
        if column not in requests.columns:
            raise ReplayError(
                f"the request frame has no {column!r} column, so the two sides cannot be paired"
            )

    offline_frame = build_training_frame(store, requests, offline_config)
    online_frame = pd.DataFrame(serve_many(store, requests.to_dict("records"), online_config))

    if len(offline_frame) != len(online_frame):
        raise ReplayError(
            f"the batch path produced {len(offline_frame)} row(s) and the serving path "
            f"{len(online_frame)}; a paired comparison needs one row each"
        )
    online_frame.insert(0, "request_id", requests["request_id"].to_numpy())
    online_frame.insert(1, spec.entity_key, requests[spec.entity_key].to_numpy())
    online_frame.insert(2, spec.time_key, requests[spec.time_key].to_numpy())

    if not offline_frame["request_id"].equals(online_frame["request_id"]):
        raise ReplayError(
            "the two frames are not aligned by request_id. Comparing them would attribute a "
            "difference in inputs to a difference in code, which is the mistake that makes most "
            "parity dashboards useless."
        )

    missing = [name for name in spec.names
               if name not in offline_frame.columns or name not in online_frame.columns]
    if missing:
        raise ReplayError(
            f"feature(s) {', '.join(missing)} are in the spec but not produced by both paths"
        )

    return Replay(
        requests=requests.reset_index(drop=True),
        offline=offline_frame.reset_index(drop=True),
        online=online_frame.reset_index(drop=True),
        offline_config=offline_config,
        online_config=online_config,
        spec=spec,
        notes={"paired_on": ["request_id", spec.entity_key, spec.time_key]},
    )
