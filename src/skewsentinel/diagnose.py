"""From per-feature evidence to a named cause, and only where the evidence names one.

Kept separate from the measurement for the same reason a diagnosis is kept separate from a blood
test:
the measurement is a fact and the diagnosis is an opinion, and opinions get revised. Every rule here
was either wrong once or nearly was, and rewriting one has to be possible without re-running the
replay. `tests/test_diagnose.py` feeds hand-built evidence straight in, which is only possible
because
the two halves do not touch.

Four rules are worth reading before the code.

**The slot swap is proved, not inferred.** Two features holding each other's values is an exact
property: serving's `a` equals the batch job's `b` and vice versa, row after row. It is checked
directly, it runs first, and it takes both features out of the evidence so that the same incident is
not also reported as two separate content disagreements.

**A constant ratio is a unit, a one-sided spread is a window.** These are the two shapes that both
show up as "differs on most rows", and they have nothing else in common. A near-constant multiple
is a
unit mistake. A one-sided difference with a variable magnitude is a window that ends in the wrong
place, and which side is wrong needs the referee.

**Which side is wrong is a separate question from whether they disagree, and parity cannot answer
it.** A training set that saw the future and a serving window that is too short produce the *same*
paired evidence. Without the referee this reports `unexplained_skew` with low confidence and says
the
arbitration would resolve it, rather than guessing. That is the honest output, and it is also the
argument for the referee existing.

**Severity comes from the decision, not from the divergence.** A feature that differs on 90% of rows
and flips no decisions is a warning. The exception is a structural cause: a unit mismatch that
happens
not to matter this week is still a unit mismatch, and it stays blocking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .compare import FeatureParity, Impact
from .findings import BLOCKING, EXPECTED, WARNING, Finding, rank
from .replay import Replay
from .spec import CATEGORICAL

#: Below this share of decisions changed, a non-structural cause is a warning rather than a page.
FLIP_RATE_FLOOR = 0.001
#: A difference this small relative to the feature's own scale is precision, not disagreement.
PRECISION_RELATIVE = 1e-5
#: Above this mismatch rate, a one-sided window difference is a logic error rather than staleness.
STALENESS_CEILING = 0.15


def _severity(cause_slug: str, impact: Impact) -> str:
    from .findings import CAUSES

    cause = CAUSES[cause_slug]
    if cause.severity != BLOCKING:
        return cause.severity
    if cause.structural:
        return BLOCKING
    return BLOCKING if impact.flip_rate >= FLIP_RATE_FLOOR else WARNING


def find_slot_swaps(replay: Replay, parities: dict[str, FeatureParity],
                    share: float = 0.9) -> list[tuple[str, str, float]]:
    """Pairs of numeric features that hold each other's values on most rows.

    Exact rather than statistical: for the pair to be reported, serving's `a` has to equal the batch
    job's `b` on at least `share` of rows, and the reverse as well.
    """
    candidates = [name for name, parity in parities.items()
                  if parity.kind != CATEGORICAL and not parity.agrees]
    found: list[tuple[str, str, float]] = []
    for index, left in enumerate(candidates):
        for right in candidates[index + 1:]:
            offline_left = pd.to_numeric(replay.offline[left], errors="coerce").to_numpy(float)
            offline_right = pd.to_numeric(replay.offline[right], errors="coerce").to_numpy(float)
            online_left = pd.to_numeric(replay.online[left], errors="coerce").to_numpy(float)
            online_right = pd.to_numeric(replay.online[right], errors="coerce").to_numpy(float)
            crossed = (np.isclose(online_left, offline_right, equal_nan=True)
                       & np.isclose(online_right, offline_left, equal_nan=True))
            rate = float(crossed.mean()) if len(crossed) else 0.0
            if rate >= share:
                found.append((left, right, rate))
    return found


def _looks_like_a_cap(replay: Replay, feature: str) -> float | None:
    """If the disagreeing rows all take one value on one side, that value is the cap."""
    left = pd.to_numeric(replay.offline[feature], errors="coerce").to_numpy(float)
    right = pd.to_numeric(replay.online[feature], errors="coerce").to_numpy(float)
    differs = ~np.isclose(left, right, equal_nan=True)
    if differs.sum() < 3:
        return None
    for side, other in ((left, right), (right, left)):
        capped = side[differs][np.isfinite(side[differs])]
        opposite = other[differs][np.isfinite(other[differs])]
        if len(capped) and len(np.unique(capped)) == 1 and len(np.unique(opposite)) > 1:
            return float(capped[0])
    return None


def _constant_on_both_sides(replay: Replay, feature: str) -> tuple[float, float] | None:
    """A single constant on each side of the disagreement: two hard-coded defaults, not a cap.

    The discriminator against `_looks_like_a_cap` is exact and worth stating. A cap leaves one side
    constant and the other varying, because only the rows above the cap are affected. Two competing
    defaults for a failed lookup leave *both* sides constant, because every affected row took the
    same fallback on each path.
    """
    left = pd.to_numeric(replay.offline[feature], errors="coerce").to_numpy(float)
    right = pd.to_numeric(replay.online[feature], errors="coerce").to_numpy(float)
    differs = ~np.isclose(left, right, equal_nan=True)
    if differs.sum() < 3:
        return None
    left_values = np.unique(left[differs & np.isfinite(left)])
    right_values = np.unique(right[differs & np.isfinite(right)])
    if len(left_values) == 1 and len(right_values) == 1:
        return float(left_values[0]), float(right_values[0])
    return None


def _rounding_step(replay: Replay, feature: str) -> int | None:
    """The decimal places serving is quantised to, when training is not."""
    left = pd.to_numeric(replay.offline[feature], errors="coerce").to_numpy(float)
    right = pd.to_numeric(replay.online[feature], errors="coerce").to_numpy(float)
    both = np.isfinite(left) & np.isfinite(right)
    if both.sum() < 20:
        return None
    for digits in range(0, 7):
        step = 10.0 ** (-digits)
        online_on_grid = np.allclose(right[both] / step, np.round(right[both] / step), atol=1e-9)
        offline_on_grid = np.allclose(left[both] / step, np.round(left[both] / step), atol=1e-9)
        if online_on_grid and not offline_on_grid:
            return digits
    return None


def _sentinel(replay: Replay, feature: str) -> float | None:
    """A single out-of-range constant on the serving side is a sentinel, not a measurement."""
    left = pd.to_numeric(replay.offline[feature], errors="coerce").to_numpy(float)
    right = pd.to_numeric(replay.online[feature], errors="coerce").to_numpy(float)
    differs = ~np.isclose(left, right, equal_nan=True)
    values = right[differs & np.isfinite(right)]
    if len(values) < 3 or len(np.unique(values)) != 1:
        return None
    candidate = float(values[0])
    reference = left[np.isfinite(left)]
    if len(np.unique(reference)) < 2:
        # With no spread on the other side there is no range to be outside of, so "far away" means
        # nothing. A constant column disagreeing with another constant column is two defaults or a
        # window fault, and calling it a sentinel would take those diagnoses away.
        return None
    low, high = float(reference.min()), float(reference.max())
    span = max(high - low, 1e-9)
    outside = candidate < low - span or candidate > high + span
    return candidate if outside else None


def _window_family(by_name: dict[str, FeatureParity], impact: Impact,
                   blame: dict[str, dict] | None, explained: set[str]) -> list[Finding]:
    """One finding for the whole group of features a window fault moved together."""
    if not blame:
        return []
    findings: list[Finding] = []

    def group(side: str, predicate) -> list[FeatureParity]:
        return [
            parity for name, parity in by_name.items()
            if name not in explained and not parity.agrees
            and (blame.get(name, {}).get("deviating_side") == side)
            and predicate(parity)
        ]

    leaked = group("training", lambda p: (p.online_lower_share or 0.0) >= 0.95)
    if len(leaked) >= 2:
        names = tuple(p.feature for p in leaked)
        worst = max(leaked, key=lambda p: p.mismatch_rate)
        findings.append(Finding(
            cause="time_travel_leak",
            severity=BLOCKING,
            headline=(f"{len(names)} window aggregate(s) are larger in training than serving can "
                      f"produce, up to {worst.mismatch_rate * 100:.1f}% of requests, and the "
                      "training path is the side that deviates from the declared semantics"),
            features=names,
            blamed_side="training",
            evidence={
                "features": {p.feature: round(p.mismatch_rate, 6) for p in leaked},
                "serving_lower_share": {p.feature: p.online_lower_share for p in leaked},
                "arbitration": {p.feature: blame.get(p.feature, {}) for p in leaked},
            },
            examples=worst.examples[:3],
        ))
        explained.update(names)
        return findings

    behind = group("serving", lambda p: p.mismatch_rate <= STALENESS_CEILING)
    if len(behind) >= 2:
        names = tuple(p.feature for p in behind)
        worst = max(behind, key=lambda p: p.mismatch_rate)
        findings.append(Finding(
            cause="stale_features",
            severity=_severity("stale_features", impact),
            headline=(f"{len(names)} feature(s) disagree on at most "
                      f"{worst.mismatch_rate * 100:.1f}% of requests, all of them rows with a very "
                      "recent event: the serving store is behind"),
            features=names,
            blamed_side="serving",
            evidence={
                "features": {p.feature: round(p.mismatch_rate, 6) for p in behind},
                "staleness_ceiling": STALENESS_CEILING,
                "flips": impact.flips,
                "arbitration": {p.feature: blame.get(p.feature, {}) for p in behind},
            },
            examples=worst.examples[:3],
        ))
        explained.update(names)
        # A stale store also moves anything else computed from the same reader, including features
        # whose difference points the other way (a older last-event makes the age *larger*). Those
        # are the same incident, so they are absorbed rather than reported again. The absorbed names
        # are listed in the evidence so nothing disappears silently.
        stragglers = [
            name for name, parity in by_name.items()
            if name not in explained and not parity.agrees
            and parity.mismatch_rate <= worst.mismatch_rate
        ]
        if stragglers:
            findings[-1].evidence["also_moved"] = stragglers
            findings[-1].features = tuple(list(names) + stragglers)
            explained.update(stragglers)
        return findings

    wrong_window = group("serving", lambda p: (p.online_lower_share or 0.0) >= 0.95
                         and p.mismatch_rate > STALENESS_CEILING)
    if len(wrong_window) >= 2:
        names = tuple(p.feature for p in wrong_window)
        worst = max(wrong_window, key=lambda p: p.mismatch_rate)
        findings.append(Finding(
            cause="window_mismatch",
            severity=BLOCKING,
            headline=(f"{len(names)} window aggregate(s) are lower at serving on up to "
                      f"{worst.mismatch_rate * 100:.1f}% of requests, and serving is the side that "
                      "deviates from the declared window"),
            features=names,
            blamed_side="serving",
            evidence={
                "features": {p.feature: round(p.mismatch_rate, 6) for p in wrong_window},
                "arbitration": {p.feature: blame.get(p.feature, {}) for p in wrong_window},
            },
            examples=worst.examples[:3],
        ))
        explained.update(names)
    return findings


def diagnose(replay: Replay, parities: list[FeatureParity], impact: Impact,
             blame: dict[str, dict] | None = None) -> list[Finding]:
    """Name every cause the evidence supports, ranked with the blocking ones first."""
    by_name = {parity.feature: parity for parity in parities}
    findings: list[Finding] = []
    explained: set[str] = set()

    # 1. The slot swap, first and exactly, so one incident is not reported as two.
    for left, right, rate in find_slot_swaps(replay, by_name):
        # The referee has an opinion here too, and it is worth carrying: a swap is almost always the
        # serving path assembling positionally, but the same evidence would appear if the *training*
        # job had been the one reordered, and those are different rollbacks.
        sides = {(blame or {}).get(name, {}).get("deviating_side") for name in (left, right)}
        sides.discard(None)
        sides.discard("neither")
        findings.append(Finding(
            cause="feature_slot_swap",
            severity=_severity("feature_slot_swap", impact),
            headline=(f"{left} and {right} hold each other's values on "
                      f"{rate * 100:.1f}% of requests"),
            features=(left, right),
            blamed_side=sides.pop() if len(sides) == 1 else ("both" if sides else None),
            evidence={"crossed_share": round(rate, 4),
                      "flip_rate": round(impact.flip_rate, 6),
                      "flips_up": impact.flips_up, "flips_down": impact.flips_down,
                      "arbitration": {name: (blame or {}).get(name, {})
                                      for name in (left, right)}},
            examples=by_name[left].examples[:3],
        ))
        explained.update({left, right})

    # 2. The window family, once. Staleness and a wrong window length always move several
    #    aggregates together, so reporting them per feature would turn one incident into three
    #    pages. Which side is at fault comes from the referee; without it these fall through to the
    #    unexplained branch, which says so.
    findings.extend(_window_family(by_name, impact, blame, explained))

    for name, parity in by_name.items():
        if name in explained or parity.agrees:
            continue
        verdict = (blame or {}).get(name, {})
        side = verdict.get("deviating_side")

        # 2. A near-constant factor is a unit, whatever else is going on.
        if parity.ratio_is_constant and parity.ratio_name:
            findings.append(Finding(
                cause="unit_mismatch",
                severity=_severity("unit_mismatch", impact),
                headline=(f"{name} differs by a constant factor of "
                          f"{parity.median_ratio:.6g} on {parity.mismatch_rate * 100:.1f}% of "
                          f"requests: {parity.ratio_name}"),
                features=(name,),
                blamed_side=side,
                evidence={"median_ratio": parity.median_ratio, "reads_as": parity.ratio_name,
                          "mismatch_rate": round(parity.mismatch_rate, 6),
                          "declared_unit": parity.unit},
                examples=parity.examples[:3],
            ))
            explained.add(name)
            continue

        # 3. A value present on one side and missing on the other.
        if parity.offline_missing != parity.online_missing:
            findings.append(Finding(
                cause="default_value_mismatch",
                severity=_severity("default_value_mismatch", impact),
                headline=(f"{name} is missing on {parity.online_missing} serving row(s) and "
                          f"{parity.offline_missing} training row(s)"),
                features=(name,),
                blamed_side=side,
                evidence={"offline_missing": parity.offline_missing,
                          "online_missing": parity.online_missing,
                          "imputed_cells_at_serving": impact.online_imputed_cells,
                          "mismatch_rate": round(parity.mismatch_rate, 6)},
                examples=parity.examples[:3],
            ))
            explained.add(name)
            continue

        sentinel = _sentinel(replay, name)
        if sentinel is not None:
            findings.append(Finding(
                cause="sentinel_value",
                severity=_severity("sentinel_value", impact),
                headline=(f"{name} is {sentinel:g} on {parity.mismatches} serving row(s), outside "
                          f"the range the training path ever produces"),
                features=(name,),
                blamed_side=side,
                evidence={"sentinel": sentinel, "rows": parity.mismatches,
                          "flip_rate": round(impact.flip_rate, 6)},
                examples=parity.examples[:3],
            ))
            explained.add(name)
            continue

        # 4. Precision: real, tiny, and not an incident.
        scale = max(abs(parity.max_abs_diff), 1e-30)
        reference = np.nanmax(np.abs(pd.to_numeric(replay.offline[name], errors="coerce")
                                    .to_numpy(float))) if parity.kind != CATEGORICAL else 1.0
        reference = float(reference) if np.isfinite(reference) else 1.0
        if (parity.kind != CATEGORICAL and impact.flips == 0
                and scale <= PRECISION_RELATIVE * max(reference, 1e-9)):
            findings.append(Finding(
                cause="precision_loss",
                severity=EXPECTED,
                headline=(f"{name} differs on {parity.mismatch_rate * 100:.1f}% of requests by at "
                          f"most {parity.max_abs_diff:.3g}, and no decision changes"),
                features=(name,),
                blamed_side=side,
                evidence={"max_abs_diff": parity.max_abs_diff,
                          "feature_scale": reference,
                          "relative": parity.max_abs_diff / max(reference, 1e-30),
                          "tolerance": parity.tolerance, "flips": impact.flips},
                examples=parity.examples[:2],
            ))
            explained.add(name)
            continue

        pair = _constant_on_both_sides(replay, name)
        if pair is not None:
            findings.append(Finding(
                cause="lookup_default_mismatch",
                severity=_severity("lookup_default_mismatch", impact),
                headline=(f"{name} falls back to {pair[0]:g} in training and "
                          f"{pair[1]:g} at serving on {parity.mismatches} request(s)"),
                features=(name,),
                blamed_side=side,
                evidence={"training_default": pair[0], "serving_default": pair[1],
                          "rows": parity.mismatches},
                examples=parity.examples[:3],
            ))
            explained.add(name)
            continue

        cap = _looks_like_a_cap(replay, name)
        if cap is not None:
            findings.append(Finding(
                cause="transform_missing",
                severity=_severity("transform_missing", impact),
                headline=(f"every disagreeing row of {name} takes the value {cap:g} on one side: "
                          f"a cap applied by one path and not the other"),
                features=(name,),
                blamed_side=side,
                evidence={"cap": cap, "rows": parity.mismatches,
                          "mismatch_rate": round(parity.mismatch_rate, 6)},
                examples=parity.examples[:3],
            ))
            explained.add(name)
            continue

        digits = _rounding_step(replay, name)
        if digits is not None:
            findings.append(Finding(
                cause="rounding_at_boundary",
                severity=EXPECTED if impact.flips == 0 else WARNING,
                headline=(f"{name} is quantised to {digits} decimal place(s) at serving and not in "
                          f"training, on {parity.mismatch_rate * 100:.1f}% of requests; "
                          f"{impact.flips} decision(s) change"),
                features=(name,),
                blamed_side=side,
                evidence={"decimal_places": digits, "max_abs_diff": parity.max_abs_diff,
                          "flips": impact.flips, "tolerance": parity.tolerance},
                examples=parity.examples[:2],
            ))
            explained.add(name)
            continue

        if parity.kind == CATEGORICAL and parity.new_categories:
            findings.append(Finding(
                cause="unseen_category",
                severity=WARNING,
                headline=(f"{name} took {len(parity.new_categories)} value(s) at serving that the "
                          f"model was never fitted on: {', '.join(parity.new_categories[:4])}"),
                features=(name,),
                blamed_side=side,
                evidence={"new_categories": list(parity.new_categories),
                          "unknown_rows": impact.online_unknown_categories},
                examples=parity.examples[:3],
            ))
            explained.add(name)
            continue

        # 6. Nothing above fits. Say so, and say what would resolve it.
        note = ("no arbitration was run, so which side deviates from the declared semantics is "
                "unknown; rerun with --referee-sample to resolve it"
                if not blame else "the arbitration did not single out a deviating side")
        findings.append(Finding(
            cause="unexplained_skew",
            severity=_severity("unexplained_skew", impact),
            confidence="low",
            headline=(f"{name} disagrees on {parity.mismatch_rate * 100:.1f}% of requests in a "
                      "shape none of the known causes describes"),
            features=(name,),
            blamed_side=side,
            evidence={"mismatch_rate": round(parity.mismatch_rate, 6),
                      "median_ratio": parity.median_ratio,
                      "serving_lower_share": parity.online_lower_share,
                      "why_low_confidence": note},
            examples=parity.examples[:3],
        ))
        explained.add(name)

    # Unseen categories are worth reporting even when the two paths agree about them, because the
    # model still cannot represent the value. Agreement is not correctness here.
    for name, parity in by_name.items():
        if name in explained or parity.kind != CATEGORICAL or not parity.new_categories:
            continue
        findings.append(Finding(
            cause="unseen_category",
            severity=WARNING,
            headline=(f"{name} took {len(parity.new_categories)} value(s) outside the model's "
                      f"vocabulary; both paths agree, and the encoder drops it"),
            features=(name,),
            evidence={"new_categories": list(parity.new_categories),
                      "unknown_rows": impact.online_unknown_categories},
        ))

    return rank(findings)
