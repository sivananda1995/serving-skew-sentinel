"""What a feature is, and what "the same value" means for it.

The whole tool rests on one question: given the same entity at the same instant, do the training
pipeline and the serving pipeline produce the same feature vector? Answering it needs facts that
neither pipeline contains.

Which columns make up the vector, and *in what order*. Whether a value is a quantity or a label,
because a 3% difference in a quantity may be noise while a different label is always a different
row. What unit a quantity is in, because seconds against milliseconds is the most common skew there
is and it looks like a 1000x outlier rather than like a bug. What counts as missing, and what a
pipeline is allowed to substitute for it. And the threshold the score is compared against, because
a feature delta that never crosses it is not an incident.

Two decisions in here are worth arguing about.

**A feature has a declared unit, and comparing two features with different declared units is an
error rather than a conversion.** The tool could convert. It refuses, because a unit mismatch
between two implementations of the same feature is exactly the bug being hunted, and a tool that
silently fixes it can never report it.

**Tolerance is per feature and defaults to exact.** A single global epsilon is the wrong shape:
`amount_sum_7d` in pence tolerates nothing, `device_score` from a remote model tolerates 1e-6, and
`seconds_since_last_txn` computed by two clocks tolerates a second. Writing one number for all
three means either drowning in false positives or missing the real one.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import SpecError

NUMERIC = "numeric"
CATEGORICAL = "categorical"
KINDS = (NUMERIC, CATEGORICAL)

# Units the tool knows how to talk about. It never converts between them; the point of declaring a
# unit is that a mismatch becomes a reportable finding instead of a silent rescale.
UNITS = ("count", "minor_units", "seconds", "milliseconds", "days", "score", "label", "none")


@dataclass(frozen=True)
class FeatureSpec:
    """One column of the model's input vector."""

    name: str
    kind: str = NUMERIC
    unit: str = "none"
    #: How far two values of this feature may differ before they are called different. Absolute.
    tolerance: float = 0.0
    #: What the offline pipeline is contractually allowed to substitute when the value is missing.
    #: `None` means missing must stay missing, and a pipeline that fills it is committing skew.
    fill_value: float | str | None = None
    #: For a categorical: the vocabulary the model was trained on. A value outside it at serving
    #: time is an out-of-vocabulary event, which is a fact worth counting rather than an error.
    vocabulary: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise SpecError(f"feature {self.name!r}: kind {self.kind!r} must be one of {KINDS}")
        if self.unit not in UNITS:
            raise SpecError(
                f"feature {self.name!r}: unit {self.unit!r} is not one of {UNITS}. The unit is "
                "declared so that a seconds-against-milliseconds mismatch between two pipelines "
                "becomes a finding instead of a silent rescale."
            )
        if self.tolerance < 0:
            raise SpecError(f"feature {self.name!r}: tolerance cannot be negative")
        if self.kind == CATEGORICAL and not self.vocabulary:
            raise SpecError(
                f"feature {self.name!r} is categorical with no vocabulary, so an unseen value at "
                "serving time cannot be told from a typo. Declare the categories the model was "
                "trained on."
            )
        if self.kind == CATEGORICAL and self.tolerance:
            raise SpecError(
                f"feature {self.name!r} is categorical, so a tolerance is meaningless: two labels "
                "are either the same label or they are not."
            )

    def agrees(self, offline: Any, online: Any) -> bool:
        """Do these two values of this feature mean the same thing?"""
        if offline is None or online is None:
            return offline is None and online is None
        if self.kind == CATEGORICAL:
            return str(offline) == str(online)
        left, right = float(offline), float(online)
        if left != left or right != right:  # NaN
            return left != left and right != right
        return abs(left - right) <= self.tolerance

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "unit": self.unit,
            "tolerance": self.tolerance,
            "fill_value": self.fill_value,
            "vocabulary": list(self.vocabulary),
            "description": self.description,
        }


@dataclass(frozen=True)
class Semantics:
    """What each feature *means*, written down once so a third implementation can arbitrate.

    Parity alone has a hole in it that took me a while to see. When the batch path and the serving
    path disagree, a paired comparison proves that one of them is wrong and cannot say which. A
    window aggregate that is systematically smaller at serving time is either a training set that
    saw
    the future or a serving window that is too short, and those have opposite fixes: revert the
    feature job, or fix the service.

    So the declared semantics live here, and `referee.py` implements them once, slowly and
    obviously,
    with no code shared with either pipeline. Then the tool compares three vectors instead of two
    and
    can name the side that deviates. This is the thing that turns "these disagree" into "serving is
    wrong", which is the difference between a dashboard and a bug report.
    """

    window_days: int = 7
    #: A window for a decision at T ends strictly before T. The transaction being scored is not
    #: evidence about itself.
    as_of: bool = True
    clip_amount_to: int | None = 25_000
    missing_device_score: float | None = 0.0
    unknown_country_risk: float = 0.0
    time_unit: str = "seconds"
    no_history_seconds: int = 30 * 86_400

    def __post_init__(self) -> None:
        if self.window_days <= 0:
            raise SpecError("window_days must be positive")
        if self.time_unit not in ("seconds", "milliseconds"):
            raise SpecError(f"time_unit {self.time_unit!r} must be seconds or milliseconds")

    def to_json(self) -> dict:
        return {
            "window_days": self.window_days,
            "as_of": self.as_of,
            "clip_amount_to": self.clip_amount_to,
            "missing_device_score": self.missing_device_score,
            "unknown_country_risk": self.unknown_country_risk,
            "time_unit": self.time_unit,
            "no_history_seconds": self.no_history_seconds,
        }


@dataclass(frozen=True)
class ModelSpec:
    """The features, in order, plus the decision rule the score feeds.

    Order is part of the spec because the most catastrophic skew in this repository is the one where
    a retrain reorders the vector and the serving code assembles it positionally. Every value is
    individually valid, every feature is present, and the model reads `country_risk` where it
    expects `device_score`. Naming the order here is what lets the tool see it.
    """

    features: tuple[FeatureSpec, ...]
    #: The score above which the decision is "act". A skew that never moves a score across this is
    #: measurable and not an incident, and saying so is most of the value of the tool.
    threshold: float = 0.5
    label: str = "is_fraud"
    entity_key: str = "entity_id"
    time_key: str = "decision_ts"
    name: str = "model"
    semantics: Semantics = field(default_factory=Semantics)

    def __post_init__(self) -> None:
        if not self.features:
            raise SpecError("a model spec with no features cannot be compared against anything")
        names = [feature.name for feature in self.features]
        duplicates = {name for name in names if names.count(name) > 1}
        if duplicates:
            raise SpecError(f"duplicate feature name(s): {', '.join(sorted(duplicates))}")
        if not 0.0 < self.threshold < 1.0:
            raise SpecError(
                f"threshold {self.threshold} must be strictly inside (0, 1); a threshold at an "
                "endpoint makes every decision the same decision and the flip rate meaningless"
            )

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(feature.name for feature in self.features)

    @property
    def numeric(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.features if f.kind == NUMERIC)

    @property
    def categorical(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.features if f.kind == CATEGORICAL)

    def feature(self, name: str) -> FeatureSpec:
        for candidate in self.features:
            if candidate.name == name:
                return candidate
        raise SpecError(f"no feature named {name!r}; the spec has {', '.join(self.names)}")

    # ---------------------------------------------------------------- io

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ModelSpec:
        unknown = set(payload) - {"features", "threshold", "label", "entity_key", "time_key",
                                  "name", "semantics"}
        if unknown:
            raise SpecError(
                f"unknown spec field(s): {', '.join(sorted(unknown))}. A typo in a spec silently "
                "changes what is compared, so it is refused rather than ignored."
            )
        raw: Sequence[Mapping[str, Any]] = payload.get("features") or ()
        features = []
        for entry in raw:
            extra = set(entry) - {"name", "kind", "unit", "tolerance", "fill_value", "vocabulary",
                                  "description"}
            if extra:
                raise SpecError(
                    f"feature {entry.get('name')!r} has unknown field(s): "
                    f"{', '.join(sorted(extra))}"
                )
            features.append(
                FeatureSpec(
                    name=entry["name"],
                    kind=entry.get("kind", NUMERIC),
                    unit=entry.get("unit", "none"),
                    tolerance=float(entry.get("tolerance", 0.0)),
                    fill_value=entry.get("fill_value"),
                    vocabulary=tuple(entry.get("vocabulary") or ()),
                    description=entry.get("description", ""),
                )
            )
        return cls(
            features=tuple(features),
            threshold=float(payload.get("threshold", 0.5)),
            label=payload.get("label", "is_fraud"),
            entity_key=payload.get("entity_key", "entity_id"),
            time_key=payload.get("time_key", "decision_ts"),
            name=payload.get("name", "model"),
            semantics=Semantics(**(payload.get("semantics") or {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> ModelSpec:
        path = Path(path)
        if not path.exists():
            raise SpecError(f"no feature spec at {path}")
        text = path.read_text()
        if path.suffix in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError as exc:  # pragma: no cover - declared dependency
                raise SpecError(f"reading {path} needs PyYAML: {exc}") from exc
            payload = yaml.safe_load(text) or {}
        else:
            payload = json.loads(text)
        if not isinstance(payload, Mapping):
            raise SpecError(f"{path} does not contain a mapping")
        return cls.from_dict(payload)

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "threshold": self.threshold,
            "label": self.label,
            "entity_key": self.entity_key,
            "time_key": self.time_key,
            "semantics": self.semantics.to_json(),
            "features": [feature.to_json() for feature in self.features],
        }


@dataclass
class UnitClash:
    """A feature the two sides declare in different units. Reported, never converted."""

    feature: str
    offline_unit: str
    online_unit: str
    ratio_hint: float | None = field(default=None)

    def to_json(self) -> dict:
        return {
            "feature": self.feature,
            "offline_unit": self.offline_unit,
            "online_unit": self.online_unit,
            "ratio_hint": self.ratio_hint,
        }
