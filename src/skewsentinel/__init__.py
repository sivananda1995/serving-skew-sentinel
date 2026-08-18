"""skewsentinel: find training and serving skew, name its cause, and say which side is wrong.

    from skewsentinel import ModelSpec, audit, build_world, build_training_frame, train

    store, requests = build_world()
    spec = ModelSpec.load("specs/fraud.yaml")
    frame = build_training_frame(store, requests)
    model = train(frame, labels, spec)
    result = audit(store, requests, spec, model)
    print(result.verdict, [f.cause for f in result.findings])

Everything else is one layer down and documented where it lives.
"""

from .attribute import Attribution, attribute
from .audit import Audit, audit
from .compare import compare_features, measure_impact
from .diagnose import diagnose
from .drift import discriminate, measure_drift, psi
from .errors import (
    AttributionError,
    ModelError,
    ReplayError,
    SentinelError,
    SpecError,
    StoreError,
)
from .findings import CAUSES, Finding
from .model import Model, train
from .offline import OfflineConfig, build_training_frame
from .online import OnlineConfig, serve
from .referee import arbitrate, blame
from .replay import Replay, replay
from .spec import FeatureSpec, ModelSpec, Semantics
from .store import Store, build_world, label_requests
from .version import __version__

__all__ = [
    "CAUSES",
    "Attribution",
    "AttributionError",
    "Audit",
    "FeatureSpec",
    "Finding",
    "Model",
    "ModelError",
    "ModelSpec",
    "OfflineConfig",
    "OnlineConfig",
    "Replay",
    "ReplayError",
    "Semantics",
    "SentinelError",
    "SpecError",
    "Store",
    "StoreError",
    "__version__",
    "arbitrate",
    "attribute",
    "audit",
    "blame",
    "build_training_frame",
    "build_world",
    "compare_features",
    "diagnose",
    "discriminate",
    "label_requests",
    "measure_drift",
    "measure_impact",
    "psi",
    "replay",
    "serve",
    "train",
]
