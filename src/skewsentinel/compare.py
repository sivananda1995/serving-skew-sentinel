"""From two feature vectors to a number somebody can act on.

Three layers, in increasing order of usefulness and decreasing order of cheapness.

**Parity, per feature.** How often do the two paths disagree, by how much, and is the difference
*shaped*? The shape is the part most tools skip and it is where the diagnosis comes from. A feature
that differs on every single row by a constant multiple of exactly 1000 is not "drifting", it is
seconds against milliseconds, and saying the second thing turns a dashboard into a bug report. So
the
ratio between the two sides is measured, and its spread is measured too, because a constant ratio
and
a noisy one mean entirely different things.

**Impact, per request.** The score each vector produces, and the distribution of the difference. A
feature can be 30% wrong and move the score by nothing, if the model barely weights it.

**Decisions.** How many requests cross the operating threshold in each direction. This is the only
number that belongs in an alert. Everything above it is diagnosis; this is severity, and the split
between flips up and flips down matters because approving fraud and declining a good customer are
not
the same incident.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .model import Model
from .replay import Replay
from .spec import CATEGORICAL, ModelSpec

#: Ratios worth naming when a feature differs by a near-constant factor. Each is a unit mistake
#: somebody has shipped: milliseconds for seconds, minutes for seconds, hours, days, pounds for
#: pence, and the two halves of a percentage.
KNOWN_RATIOS = {
    1000.0: "milliseconds where seconds were expected",
    0.001: "seconds where milliseconds were expected",
    60.0: "seconds where minutes were expected",
    3600.0: "seconds where hours were expected",
    86400.0: "seconds where days were expected",
    100.0: "minor units where major units were expected",
    0.01: "major units where minor units were expected",
}
RATIO_TOLERANCE = 0.02


@dataclass
class FeatureParity:
    """What the two paths did to one feature."""

    feature: str
    kind: str
    unit: str
    tolerance: float
    rows: int = 0
    mismatches: int = 0
    offline_missing: int = 0
    online_missing: int = 0
    max_abs_diff: float = 0.0
    median_abs_diff: float = 0.0
    median_ratio: float | None = None
    #: Of the rows that disagree, the share where serving is *lower* than the batch job. A skew with
    #: a one-sided sign is a different animal from a noisy one: a window aggregate that is
    #: systematically smaller at serving time is the signature of a training set that saw the
    #future,
    #: and a leak reported as "noise" is a leak nobody fixes.
    online_lower_share: float | None = None
    ratio_is_constant: bool = False
    ratio_name: str | None = None
    new_categories: tuple[str, ...] = ()
    examples: list[dict] = field(default_factory=list)

    @property
    def mismatch_rate(self) -> float:
        return self.mismatches / self.rows if self.rows else 0.0

    @property
    def agrees(self) -> bool:
        return self.mismatches == 0

    def to_json(self) -> dict:
        return {
            "feature": self.feature,
            "kind": self.kind,
            "unit": self.unit,
            "tolerance": self.tolerance,
            "rows": self.rows,
            "mismatches": self.mismatches,
            "mismatch_rate": round(self.mismatch_rate, 6),
            "offline_missing": self.offline_missing,
            "online_missing": self.online_missing,
            "max_abs_diff": self.max_abs_diff,
            "median_abs_diff": self.median_abs_diff,
            "median_ratio": self.median_ratio,
            "online_lower_share": self.online_lower_share,
            "ratio_is_constant": self.ratio_is_constant,
            "ratio_name": self.ratio_name,
            "new_categories": list(self.new_categories),
            "examples": self.examples,
        }


def _name_ratio(ratio: float) -> str | None:
    for known, description in KNOWN_RATIOS.items():
        if abs(ratio - known) <= RATIO_TOLERANCE * known:
            return description
    return None


def compare_features(replay: Replay, max_examples: int = 5) -> list[FeatureParity]:
    """Per-feature parity for a matched replay."""
    spec = replay.spec
    results: list[FeatureParity] = []

    for feature in spec.features:
        offline = replay.offline[feature.name]
        online = replay.online[feature.name]
        parity = FeatureParity(
            feature=feature.name, kind=feature.kind, unit=feature.unit,
            tolerance=feature.tolerance, rows=len(offline),
        )

        if feature.kind == CATEGORICAL:
            left = offline.astype(str).to_numpy()
            right = online.astype(str).to_numpy()
            differs = left != right
            parity.mismatches = int(differs.sum())
            known = set(feature.vocabulary)
            parity.new_categories = tuple(sorted({v for v in right if v not in known}))
        else:
            left = pd.to_numeric(offline, errors="coerce").to_numpy(np.float64)
            right = pd.to_numeric(online, errors="coerce").to_numpy(np.float64)
            left_missing = ~np.isfinite(left)
            right_missing = ~np.isfinite(right)
            parity.offline_missing = int(left_missing.sum())
            parity.online_missing = int(right_missing.sum())
            # A value missing on exactly one side is a mismatch whatever the tolerance says.
            one_sided = left_missing ^ right_missing
            both_present = ~left_missing & ~right_missing
            difference = np.zeros_like(left)
            difference[both_present] = np.abs(left[both_present] - right[both_present])
            differs = one_sided | (both_present & (difference > feature.tolerance))
            parity.mismatches = int(differs.sum())
            if both_present.any():
                parity.max_abs_diff = float(difference[both_present].max())
            if differs.any() and (differs & both_present).any():
                comparable = differs & both_present
                parity.median_abs_diff = float(np.median(difference[comparable]))
                parity.online_lower_share = float(
                    (right[comparable] < left[comparable]).mean()
                )
                usable = comparable & (left != 0)
                if usable.any():
                    ratios = right[usable] / left[usable]
                    parity.median_ratio = float(np.median(ratios))
                    spread = float(np.percentile(ratios, 95) - np.percentile(ratios, 5))
                    reference = max(abs(parity.median_ratio), 1e-12)
                    parity.ratio_is_constant = spread <= RATIO_TOLERANCE * reference
                    if parity.ratio_is_constant:
                        parity.ratio_name = _name_ratio(parity.median_ratio)

        for position in np.flatnonzero(differs)[:max_examples]:
            parity.examples.append({
                "request_id": int(replay.requests["request_id"].iloc[position]),
                "entity_id": int(replay.requests[spec.entity_key].iloc[position]),
                "offline": _jsonable(offline.iloc[position]),
                "online": _jsonable(online.iloc[position]),
            })
        results.append(parity)
    return results


def _jsonable(value):
    if value is None:
        return None
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return str(value)


@dataclass
class Impact:
    """What the feature differences did to the score and to the decision."""

    rows: int = 0
    mean_abs_delta: float = 0.0
    p95_abs_delta: float = 0.0
    max_abs_delta: float = 0.0
    threshold: float = 0.5
    offline_alerts: int = 0
    online_alerts: int = 0
    flips: int = 0
    flips_up: int = 0
    flips_down: int = 0
    offline_imputed_cells: int = 0
    online_imputed_cells: int = 0
    online_unknown_categories: int = 0
    offline_auc: float | None = None
    online_auc: float | None = None
    worst: list[dict] = field(default_factory=list)

    @property
    def flip_rate(self) -> float:
        return self.flips / self.rows if self.rows else 0.0

    @property
    def auc_gap(self) -> float | None:
        if self.offline_auc is None or self.online_auc is None:
            return None
        return self.offline_auc - self.online_auc

    def to_json(self) -> dict:
        return {
            "rows": self.rows,
            "mean_abs_score_delta": self.mean_abs_delta,
            "p95_abs_score_delta": self.p95_abs_delta,
            "max_abs_score_delta": self.max_abs_delta,
            "threshold": self.threshold,
            "offline_alerts": self.offline_alerts,
            "online_alerts": self.online_alerts,
            "flips": self.flips,
            "flips_up": self.flips_up,
            "flips_down": self.flips_down,
            "flip_rate": round(self.flip_rate, 6),
            "offline_imputed_cells": self.offline_imputed_cells,
            "online_imputed_cells": self.online_imputed_cells,
            "online_unknown_categories": self.online_unknown_categories,
            "offline_auc": self.offline_auc,
            "online_auc": self.online_auc,
            "auc_gap": self.auc_gap,
            "worst": self.worst,
        }


def measure_impact(model: Model, replay: Replay, labels: np.ndarray | None = None,
                   max_examples: int = 5) -> Impact:
    """Score both vectors, and count the decisions that change."""
    offline = model.score(replay.offline)
    online = model.score(replay.online)
    delta = online.probability - offline.probability
    absolute = np.abs(delta)

    offline_decisions = offline.decisions(model.threshold)
    online_decisions = online.decisions(model.threshold)
    flips = offline_decisions != online_decisions

    impact = Impact(
        rows=len(delta),
        mean_abs_delta=float(absolute.mean()) if len(absolute) else 0.0,
        p95_abs_delta=float(np.percentile(absolute, 95)) if len(absolute) else 0.0,
        max_abs_delta=float(absolute.max()) if len(absolute) else 0.0,
        threshold=model.threshold,
        offline_alerts=int(offline_decisions.sum()),
        online_alerts=int(online_decisions.sum()),
        flips=int(flips.sum()),
        flips_up=int((flips & (online_decisions == 1)).sum()),
        flips_down=int((flips & (online_decisions == 0)).sum()),
        offline_imputed_cells=offline.imputed_cells,
        online_imputed_cells=online.imputed_cells,
        online_unknown_categories=online.unknown_categories,
    )

    if labels is not None and len(np.unique(labels)) > 1:
        from .model import auc

        impact.offline_auc = round(auc(labels, offline.probability), 4)
        impact.online_auc = round(auc(labels, online.probability), 4)

    for position in np.argsort(-absolute)[:max_examples]:
        if absolute[position] == 0:
            break
        impact.worst.append({
            "request_id": int(replay.requests["request_id"].iloc[position]),
            "entity_id": int(replay.requests[replay.spec.entity_key].iloc[position]),
            "offline_score": round(float(offline.probability[position]), 6),
            "online_score": round(float(online.probability[position]), 6),
            "delta": round(float(delta[position]), 6),
            "decision_flipped": bool(flips[position]),
        })
    return impact


def unit_clashes(parities: list[FeatureParity], spec: ModelSpec) -> list[dict]:
    """Features whose difference is a constant factor that matches a known unit mistake."""
    del spec
    return [
        {
            "feature": parity.feature,
            "ratio": parity.median_ratio,
            "reads_as": parity.ratio_name,
            "mismatch_rate": round(parity.mismatch_rate, 6),
        }
        for parity in parities
        if parity.ratio_is_constant and parity.ratio_name and parity.mismatch_rate > 0.5
    ]
