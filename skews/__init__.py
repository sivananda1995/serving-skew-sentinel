"""Injected skews. Every detection claim in this repository is measured against one of these."""

from .scenarios import SCENARIOS, Scenario, build_case, fit_model, world

__all__ = ["SCENARIOS", "Scenario", "build_case", "fit_model", "world"]
