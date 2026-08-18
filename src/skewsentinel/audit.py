"""One pass over everything, in the order that makes each step cheap enough to be worth doing.

The sequence matters. Parity is cheap and answers whether there is anything to look at. Impact is
one
scoring pass and converts a divergence into a decision count, which is what decides severity. The
referee is the expensive one, a full scan per request, so it runs on a sample and only when asked,
and
its arbitration is what upgrades "these disagree" to "serving is wrong". Attribution comes last
because
it only has meaning once the score is known to have moved. Drift is orthogonal to all of it and
runs on
the serving vectors alone.

Everything returns one JSON payload, and every renderer works from that payload rather than from the
objects, so what a human reads and what a machine reads cannot diverge.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .attribute import Attribution, attribute
from .compare import Impact, compare_features, measure_impact, unit_clashes
from .diagnose import diagnose
from .drift import FeatureDrift, discriminate, measure_drift, split_by_time
from .errors import AttributionError
from .findings import Finding
from .model import Model
from .offline import OfflineConfig
from .online import OnlineConfig
from .referee import arbitrate, blame
from .replay import Replay, replay
from .spec import ModelSpec
from .store import Store


@dataclass
class Audit:
    """Everything one run observed, decided, and could not decide."""

    replay: Replay
    parities: list = field(default_factory=list)
    impact: Impact = field(default_factory=Impact)
    findings: list[Finding] = field(default_factory=list)
    blame: dict[str, dict] = field(default_factory=dict)
    drift: list[FeatureDrift] = field(default_factory=list)
    attribution: Attribution | None = None
    attribution_error: str | None = None
    referee_rows: int = 0
    elapsed_ms: float = 0.0

    @property
    def skew_present(self) -> bool:
        return any(not parity.agrees for parity in self.parities)

    @property
    def drift_present(self) -> bool:
        return any(item.moved for item in self.drift)

    @property
    def verdict(self) -> str:
        if any(finding.blocking for finding in self.findings):
            return "skew"
        if self.findings:
            return "noted"
        return "parity"

    @property
    def exit_code(self) -> int:
        return {"parity": 0, "noted": 0, "skew": 1}[self.verdict]

    def to_json(self) -> dict:
        return {
            "spec": self.replay.spec.to_json(),
            "verdict": self.verdict,
            "replay": self.replay.to_json(),
            "impact": self.impact.to_json(),
            "parity": [parity.to_json() for parity in self.parities],
            "unit_clashes": unit_clashes(self.parities, self.replay.spec),
            "findings": [finding.to_json() for finding in self.findings],
            "arbitration": {
                "rows": self.referee_rows,
                "verdicts": self.blame,
                "ran": bool(self.blame),
            },
            "drift": {
                "features": [item.to_json() for item in self.drift],
                "ran": bool(self.drift),
            },
            "discriminator": discriminate(self.skew_present, self.drift_present),
            "attribution": self.attribution.to_json() if self.attribution else None,
            "attribution_error": self.attribution_error,
            "elapsed_ms": round(self.elapsed_ms, 1),
        }


def audit(store: Store, requests: pd.DataFrame, spec: ModelSpec, model: Model, *,
          offline_config: OfflineConfig | None = None,
          online_config: OnlineConfig | None = None,
          labels: np.ndarray | None = None,
          referee_sample: int | None = 200,
          attribution_sample: int = 300,
          drift: bool = True,
          seed: int = 20260818) -> Audit:
    """Replay both paths and say what is wrong, which side is wrong, and what it costs."""
    started = time.perf_counter()
    paired = replay(store, requests, spec, offline_config=offline_config,
                    online_config=online_config)

    result = Audit(replay=paired)
    result.parities = compare_features(paired)
    result.impact = measure_impact(model, paired, labels)

    if referee_sample:
        judged = arbitrate(store, requests, spec, sample=referee_sample, seed=seed)
        result.blame = blame(paired.offline, paired.online, judged, spec)
        result.referee_rows = len(judged)

    result.findings = diagnose(paired, result.parities, result.impact, result.blame or None)

    if drift:
        reference, current = split_by_time(paired.online, spec.time_key)
        result.drift = measure_drift(paired.online, spec.numeric, reference, current)

    if result.skew_present:
        try:
            result.attribution = attribute(model, paired, sample=attribution_sample, seed=seed)
        except AttributionError as exc:
            # A refusal is recorded rather than swallowed: the report says why there is no
            # attribution, which is more useful than an empty section.
            result.attribution_error = str(exc)

    result.elapsed_ms = (time.perf_counter() - started) * 1000
    return result
