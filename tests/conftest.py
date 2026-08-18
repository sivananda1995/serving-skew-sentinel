"""Shared fixtures. The world and the model are built once per session, because fitting is
the slow part and every test wants the same one.

Everything here is deterministic and offline: no network, no clock, one seed. `pytest` with
no arguments runs the whole suite, fits a real scikit-learn model, and replays every injected
skew.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from skews import fit_model, world  # noqa: E402
from skewsentinel import ModelSpec  # noqa: E402


@pytest.fixture(scope="session")
def spec() -> ModelSpec:
    return ModelSpec.load(str(ROOT / "specs" / "fraud.yaml"))


@pytest.fixture(scope="session")
def built(spec):
    """The store, the requests, the fitted model, the labels and the honest features."""
    store, requests = world()
    model, labels, honest = fit_model(store, requests, spec)
    return {"store": store, "requests": requests, "model": model, "labels": labels,
            "honest": honest}


@pytest.fixture(scope="session")
def store(built):
    return built["store"]


@pytest.fixture(scope="session")
def requests(built):
    return built["requests"]


@pytest.fixture(scope="session")
def model(built):
    return built["model"]


@pytest.fixture(scope="session")
def labels(built):
    return built["labels"]


@pytest.fixture(scope="session")
def honest(built):
    """The training frame built by the offline path, which is the reference for everything else."""
    return built["honest"]
