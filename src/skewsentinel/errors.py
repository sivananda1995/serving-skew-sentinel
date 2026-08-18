"""Every way this tool refuses to answer.

A skew detector that guesses is worse than none. A false "no skew" retires a real incident and
sends someone looking at the model instead of the pipeline; a false "skew" sends them rewriting a
feature that was always correct. So each of these is raised where the tool would otherwise have to
assume something it cannot check, and every message says what to pass to make the question
answerable.
"""

from __future__ import annotations


class SentinelError(Exception):
    """Base class, so a caller can catch everything this package raises and nothing else."""


class SpecError(SentinelError):
    """The feature spec is not answerable as written.

    Raised for a feature with no declared kind, a categorical with no vocabulary, a numeric with a
    unit on one side and not the other, or a threshold outside [0, 1].
    """


class StoreError(SentinelError):
    """The feature store cannot serve the request: a missing column, an unsorted event log, a
    request timestamp before the store's own history begins."""


class ReplayError(SentinelError):
    """The two paths could not be compared for the same entities at the same instants."""


class ModelError(SentinelError):
    """The model cannot score what it was handed, or was never fitted."""


class AttributionError(SentinelError):
    """An attribution was asked for that cannot be computed honestly at this feature count."""
