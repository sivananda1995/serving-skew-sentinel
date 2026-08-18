"""The causes this tool is allowed to name, and what each one means for whoever is on call.

"Training and serving disagree" is not a finding, it is the start of one. The useful output names
the
mechanism, because the mechanism decides the fix and the owner. A unit mismatch is a one-line change
in the serving code. A training set that saw the future is a feature job to revert and a model to
retrain. A stale cache is an infrastructure ticket. A precision difference is usually nothing at
all,
and saying so is as valuable as the alarms, because a monitor that cannot stay quiet gets muted.

Severity is not a number. `blocking` fails the gate, `warning` does not, and `expected` exists for
the
differences that are real, measurable, and correct: float32 in the serving runtime, a rounded value
across a JSON boundary. Those are reported and they do not wake anyone.

Every cause here has an injector in `skews/` and a row in the detection matrix. A cause with no
injector is a claim with no evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

BLOCKING = "blocking"
WARNING = "warning"
EXPECTED = "expected"
ORDER = {BLOCKING: 0, WARNING: 1, EXPECTED: 2}


@dataclass(frozen=True)
class Cause:
    slug: str
    title: str
    meaning: str
    action: str
    severity: str = BLOCKING
    #: True when the mechanism is a structural defect that is worth fixing even if today's traffic
    #: happens not to cross the decision threshold. A unit mismatch is one bad week away from
    #: mattering; a rounding difference is not.
    structural: bool = False


CAUSES: dict[str, Cause] = {
    "feature_slot_swap": Cause(
        "feature_slot_swap", "feature slots swapped",
        "Two features hold each other's values: serving assembles the vector positionally and "
        "the order it was built against is not the order the model was fitted on. Every value is "
        "individually valid and every feature is present, which is why nothing upstream complains.",
        "Stop assembling the vector by position. Address features by name at the boundary and "
        "assert the order against the model artefact at load time. Until that ships, roll back "
        "to the model version whose order the serving code was written for.",
        structural=True,
    ),
    "unit_mismatch": Cause(
        "unit_mismatch", "unit mismatch",
        "The two paths report the same quantity in different units. The difference is a "
        "near-constant factor, which is what tells it apart from noise or drift.",
        "Fix the unit at the boundary that is wrong, and give the feature a declared unit in the "
        "spec so the next occurrence is a failed check rather than a silent rescale.",
        structural=True,
    ),
    "time_travel_leak": Cause(
        "time_travel_leak", "training set saw the future",
        "The batch job's window aggregates include events that had not happened at the decision "
        "instant, so the training feature is systematically larger than anything serving can "
        "produce. Offline metrics improve and the model cannot reproduce them in production.",
        "Make the aggregation as-of the decision instant: the window must end strictly before "
        "it. Then retrain, because the current model was fitted on features that do not exist at "
        "serving time. `experiments/leakage_cost.py` measures what the offline metric was "
        "overstating.",
        structural=True,
    ),
    "window_mismatch": Cause(
        "window_mismatch", "window length disagrees",
        "Both paths aggregate over a window and the windows are different lengths. Serving "
        "deviates from the declared semantics, so the training set is the one to trust.",
        "Set the window from the spec in both places rather than from a literal in each. This is "
        "the cheapest of the window faults to fix and the easiest to reintroduce.",
        structural=True,
    ),
    "stale_features": Cause(
        "stale_features", "serving reads a stale store",
        "Serving agrees with the declared semantics on most rows and disagrees on the few whose "
        "window includes a very recent event. That is a feature store that is behind, not a "
        "logic error: the disagreement is concentrated in the newest data.",
        "Measure the store's actual lag and decide whether the model can tolerate it. If it can, "
        "put the lag in the spec as a tolerance so the check stops firing; if it cannot, the fix "
        "is infrastructure rather than code.",
        severity=WARNING,
    ),
    "default_value_mismatch": Cause(
        "default_value_mismatch", "different defaults for a missing value",
        "One path substitutes a value where the other leaves it missing, or they substitute "
        "different values. The model then sees a number that means \"we do not know\" as though "
        "it were a measurement.",
        "Put the fill value in the spec and read it from there on both sides. If the feature is "
        "genuinely often missing, a missing-indicator column is usually better than any fill.",
    ),
    "sentinel_value": Cause(
        "sentinel_value", "a sentinel where a value should be",
        "Serving writes an out-of-range constant, the classic -999, in place of a missing value. "
        "Worse than passing the gap through: the model treats it as a real and extreme "
        "observation, so the score moves hard in one direction.",
        "Remove the sentinel. Represent missing as missing and let the documented fill apply. "
        "This is usually the highest impact per line of code changed of anything in this taxonomy.",
    ),
    "transform_missing": Cause(
        "transform_missing", "a transform applied on one side only",
        "The disagreeing rows all take the same value on one side, which is the signature of a "
        "cap, a floor or a clip that one path applies and the other does not.",
        "Move the transform into shared code, or into the model artefact where both paths load "
        "it. A winsorisation duplicated by hand in two languages will diverge again.",
    ),
    "lookup_default_mismatch": Cause(
        "lookup_default_mismatch", "different default for an unknown key",
        "A lookup missed on both sides and the two paths substituted different constants for the "
        "miss. Every disagreeing row takes one value in training and a different single value at "
        "serving, which is the signature of two hard-coded defaults rather than of a transform.",
        "Put the unknown-key default in the spec and read it from there on both sides. Then "
        "decide whether a miss should score at all: a default that happens to sit in the middle "
        "of the trained range is a silent vote, not a neutral one.",
    ),
    "rounding_at_boundary": Cause(
        "rounding_at_boundary", "rounded crossing a serialisation boundary",
        "The serving values all sit on a coarse decimal grid and the training values do not. A "
        "float lost digits crossing an API, usually a JSON encoder with a fixed precision.",
        "If the decisions do not move, record the precision in the feature's tolerance and stop "
        "checking below it. If they do move, the encoder's precision is a model input and "
        "belongs in the spec rather than in a serialiser's defaults.",
        severity=WARNING,
    ),
    "unseen_category": Cause(
        "unseen_category", "a category the model never saw",
        "Serving produced a categorical value outside the vocabulary the model was fitted on. "
        "The encoder maps it to nothing, so the row is scored as though the feature were absent.",
        "Decide the policy deliberately: an explicit other bucket in the vocabulary, or a "
        "rejection at the boundary. The current behaviour is an accident of the encoder rather "
        "than a decision.",
        severity=WARNING,
    ),
    "precision_loss": Cause(
        "precision_loss", "precision lost, decisions unchanged",
        "The two paths differ by an amount far below anything the feature means: float32 in the "
        "serving runtime, or rounding across a serialisation boundary. Real, measurable, and not "
        "an incident.",
        "Nothing, unless the spec's tolerance for this feature is tighter than the platform can "
        "actually deliver, in which case the tolerance is what is wrong.",
        severity=EXPECTED,
    ),
    "population_drift": Cause(
        "population_drift", "the population moved, both paths agree",
        "The feature distribution has shifted against the reference window while training and "
        "serving still compute it identically. That is the world changing, not the code "
        "disagreeing.",
        "This is a retraining question, not a bug. Compare against the label distribution before "
        "acting: a moved input with stable performance may need nothing.",
        severity=WARNING,
    ),
    "unexplained_skew": Cause(
        "unexplained_skew", "unexplained disagreement",
        "The two paths disagree on this feature in a shape none of the known causes describes.",
        "Read the example rows in the report. If a new mechanism is needed it belongs in "
        "`findings.py` with an injector in `skews/` and a row in the detection matrix, because a "
        "cause with no injector is a claim with no evidence.",
    ),
}


@dataclass
class Finding:
    """One named cause, the features it covers, and the evidence behind it."""

    cause: str
    severity: str
    headline: str
    features: tuple[str, ...] = ()
    evidence: dict = field(default_factory=dict)
    examples: list[dict] = field(default_factory=list)
    confidence: str = "high"
    #: Which side deviates from the declared semantics, when the referee was run.
    blamed_side: str | None = None

    @property
    def detail(self) -> Cause:
        return CAUSES[self.cause]

    @property
    def blocking(self) -> bool:
        return self.severity == BLOCKING

    def to_json(self) -> dict:
        return {
            "cause": self.cause,
            "title": self.detail.title,
            "severity": self.severity,
            "confidence": self.confidence,
            "headline": self.headline,
            "features": list(self.features),
            "meaning": self.detail.meaning,
            "action": self.detail.action,
            "structural": self.detail.structural,
            "blamed_side": self.blamed_side,
            "evidence": self.evidence,
            "examples": self.examples,
        }


def rank(findings: list[Finding]) -> list[Finding]:
    """Blocking first, then warnings, then the expected ones. Stable inside a severity."""
    return sorted(findings, key=lambda item: (ORDER[item.severity], item.cause))
