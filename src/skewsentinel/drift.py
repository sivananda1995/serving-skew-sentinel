"""The other thing that makes a feature distribution move, and how to tell the two apart.

Skew and drift get monitored by the same dashboards and they are not the same problem. Skew is two
implementations disagreeing about one instant: the fix is a code change. Drift is one implementation
watching the world change: the fix, if there is one, is a retrain. Reporting drift as skew sends an
engineer to read a feature job that is working correctly. Reporting skew as drift schedules a
retrain
that bakes the bug into the next model.

They are distinguishable because they are measured differently, and that difference is the whole
point of this module sitting next to `compare.py`:

* skew is a **paired** comparison, same entity, same instant, two implementations;
* drift is an **unpaired** comparison, one implementation, two time windows, different populations.

So the tool computes both and reports the quadrant. Skew high with drift low is a code bug. Drift
high
with skew zero is the world moving, and the tool says so rather than paging anyone. Both high is the
uncomfortable one, and it is uncomfortable in production too: a shared upstream change can move both
paths *together*, which a drift monitor sees and a parity check does not, and that is exactly the
case
where a parity-only tool reports "no change" during a real incident.

Two notes on the statistics, because the defaults are where these get quietly wrong.

**The bins come from the reference window, by quantile.** Equal-width bins on a skewed feature put
almost every row in one bucket and the index goes numb; bins fitted to the current window instead of
the reference make the measure non-comparable between runs.

**Empty buckets are floored rather than dropped.** A category present in the reference and absent
now
is the most informative thing a drift measure can find, and dividing by its zero share yields
infinity, so implementations tend to drop it and lose the finding. The floor keeps it, and the floor
value is reported so the number can be reproduced.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

#: The share substituted for an empty bucket. Reported alongside every index so that a large value
#: driven by one empty bucket can be recognised as such.
EPSILON = 1e-4
#: The conventional reading of a population stability index. Written down because a threshold nobody
#: wrote down is a threshold nobody can argue with.
PSI_BANDS = ((0.10, "stable"), (0.25, "moved"), (float("inf"), "moved a lot"))


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10,
        epsilon: float = EPSILON) -> tuple[float, list[dict]]:
    """Population stability index, with quantile bins fitted to the reference window."""
    reference = np.asarray(reference, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if len(reference) < bins or len(current) == 0:
        return 0.0, []

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if len(edges) < 3:
        return 0.0, []
    edges[0], edges[-1] = -np.inf, np.inf

    reference_counts, _ = np.histogram(reference, bins=edges)
    current_counts, _ = np.histogram(current, bins=edges)
    reference_share = np.maximum(reference_counts / len(reference), epsilon)
    current_share = np.maximum(current_counts / len(current), epsilon)
    contributions = (current_share - reference_share) * np.log(current_share / reference_share)

    detail = [
        {
            "bin": index,
            "low": None if not np.isfinite(edges[index]) else float(edges[index]),
            "high": None if not np.isfinite(edges[index + 1]) else float(edges[index + 1]),
            "reference_share": float(reference_share[index]),
            "current_share": float(current_share[index]),
            "contribution": float(contributions[index]),
            "floored": bool(current_counts[index] == 0 or reference_counts[index] == 0),
        }
        for index in range(len(contributions))
    ]
    return float(contributions.sum()), detail


def ks(reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic and p-value, or zeros when it cannot be computed."""
    from scipy.stats import ks_2samp

    reference = np.asarray(reference, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if len(reference) < 5 or len(current) < 5:
        return 0.0, 1.0
    result = ks_2samp(reference, current)
    return float(result.statistic), float(result.pvalue)


def band(value: float) -> str:
    for limit, name in PSI_BANDS:
        if value < limit:
            return name
    return "moved a lot"  # pragma: no cover - the last band is unbounded


@dataclass
class FeatureDrift:
    feature: str
    psi: float = 0.0
    band: str = "stable"
    ks_statistic: float = 0.0
    ks_pvalue: float = 1.0
    reference_rows: int = 0
    current_rows: int = 0
    reference_mean: float = 0.0
    current_mean: float = 0.0
    floored_bins: int = 0
    bins: list[dict] = field(default_factory=list)

    @property
    def moved(self) -> bool:
        return self.psi >= PSI_BANDS[0][0]

    def to_json(self) -> dict:
        return {
            "feature": self.feature,
            "psi": round(self.psi, 6),
            "band": self.band,
            "ks_statistic": round(self.ks_statistic, 6),
            "ks_pvalue": self.ks_pvalue,
            "reference_rows": self.reference_rows,
            "current_rows": self.current_rows,
            "reference_mean": self.reference_mean,
            "current_mean": self.current_mean,
            "floored_bins": self.floored_bins,
            "epsilon": EPSILON,
        }


def measure_drift(frame: pd.DataFrame, features: tuple[str, ...], reference: np.ndarray,
                  current: np.ndarray, bins: int = 10) -> list[FeatureDrift]:
    """Per-feature drift between two windows of the same pipeline's output."""
    results = []
    for name in features:
        values = pd.to_numeric(frame[name], errors="coerce").to_numpy(np.float64)
        left, right = values[reference], values[current]
        index, detail = psi(left, right, bins=bins)
        statistic, pvalue = ks(left, right)
        finite_left = left[np.isfinite(left)]
        finite_right = right[np.isfinite(right)]
        results.append(FeatureDrift(
            feature=name,
            psi=index,
            band=band(index),
            ks_statistic=statistic,
            ks_pvalue=pvalue,
            reference_rows=int(len(finite_left)),
            current_rows=int(len(finite_right)),
            reference_mean=float(finite_left.mean()) if len(finite_left) else 0.0,
            current_mean=float(finite_right.mean()) if len(finite_right) else 0.0,
            floored_bins=sum(1 for entry in detail if entry["floored"]),
            bins=detail,
        ))
    return results


def split_by_time(frame: pd.DataFrame, time_key: str = "decision_ts",
                  at: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Reference and current masks, split at a quantile of the decision time."""
    times = frame[time_key].to_numpy()
    cut = np.quantile(times, at)
    return times < cut, times >= cut


QUADRANTS = {
    (False, False): ("agree",
                     "The two paths agree and the population has not moved. Nothing to do."),
    (True, False): ("skew_only",
                    "The two paths disagree on identical inputs while the population is stable. "
                    "This is a code defect: fix the pipeline, and do not retrain, because a "
                    "retrain would "
                    "fit the model to the bug."),
    (False, True): ("drift_only",
                    "The two paths agree on identical inputs and the population has moved. "
                    "Nothing here is broken. Whether it needs a retrain is a question about "
                    "performance "
                    "against labels, not about parity."),
    (True, True): ("both",
                   "The population has moved *and* the two paths disagree. Fix the parity defect "
                   "first: a retrain on a skewed training set makes the skew permanent. Note "
                   "that a shared upstream change can move both paths together, which drift "
                   "sees and a "
                   "parity check cannot, so neither signal alone would have been enough here."),
}


def discriminate(skew_present: bool, drift_present: bool) -> dict:
    """The quadrant, named, with the action that follows from it."""
    slug, guidance = QUADRANTS[(bool(skew_present), bool(drift_present))]
    return {"quadrant": slug, "skew": bool(skew_present), "drift": bool(drift_present),
            "guidance": guidance}
