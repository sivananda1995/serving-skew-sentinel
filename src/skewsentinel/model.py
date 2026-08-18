"""A small, deterministic model, and the two things it is asked for: a score and a decision.

Nothing here is novel modelling. The model exists so that a feature difference can be converted into
the only currency that matters, which is whether the decision changes. A tool that reports "feature
`seconds_since_last_txn` differs on 100% of requests" has told an on-call engineer nothing about
whether to page anyone. A tool that reports "and 0.6% of decisions flip, 4 of them from decline to
approve" has.

Three implementation notes that are load-bearing rather than incidental.

**The categorical encoder is pinned to the spec's vocabulary.** Fitting a one-hot encoder on the
training data means the encoding silently depends on which categories happened to appear, and a
retrain on a different month produces a different vector layout for the same feature. Pinning it to
the declared vocabulary is what makes the model's input layout a property of the spec rather than of
the sample.

**Missing values are imputed with the training mean, and the count is reported.** That is what most
serving stacks do, and they do it silently. Doing it silently here would hide the default-value skew
this repository is built to find, so `score` returns the number of cells it had to fill and the
report prints it. An imputation nobody counted is a skew nobody found.

**The operating point comes from the spec, and the fit only proposes one.** A threshold
hard-coded at 0.5 is a fraud model that never fires, so `train` calibrates one from a target alert
rate and reports it as `calibrated_threshold`. It does not use it. Decisions are taken at the
threshold the spec declares, because a threshold recalibrated on the data being audited moves
between runs, and then a change in the flip count could mean the pipeline broke or could mean the
operating point drifted, and the report cannot say which. So the spec declares the number and the
fit checks it: `tests/test_model.py` fails when the declared and calibrated values grow apart, which
is the signal that the pinned value needs re-deriving rather than the tool needs loosening.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .errors import ModelError
from .spec import ModelSpec


@dataclass
class Scored:
    """Scores for a matrix, plus what had to be assumed to produce them."""

    probability: np.ndarray
    imputed_cells: int = 0
    imputed_rows: int = 0
    unknown_categories: int = 0

    def decisions(self, threshold: float) -> np.ndarray:
        return (self.probability >= threshold).astype(np.int64)

    def to_json(self) -> dict:
        return {
            "rows": int(len(self.probability)),
            "mean_score": float(np.mean(self.probability)) if len(self.probability) else 0.0,
            "imputed_cells": self.imputed_cells,
            "imputed_rows": self.imputed_rows,
            "unknown_categories": self.unknown_categories,
        }


@dataclass
class Model:
    """A fitted logistic model over the spec's features, in the spec's order."""

    spec: ModelSpec
    coefficients: np.ndarray
    intercept: float
    means: dict[str, float]
    scales: dict[str, float]
    threshold: float = 0.5
    columns: tuple[str, ...] = ()
    training_rows: int = 0
    training_auc: float = 0.0
    alert_rate: float = 0.0
    notes: dict = field(default_factory=dict)

    # ----------------------------------------------------------------- design matrix

    def design(self, frame: pd.DataFrame) -> tuple[np.ndarray, Scored]:
        """Turn a feature frame into the matrix this model was fitted on.

        Column order comes from the spec, never from the frame. A frame whose columns arrive in a
        different order produces the same matrix, which is the whole reason the swap skew in
        `online.py` has to be injected at the *value* level to be dangerous: a name-addressed
        assembly cannot be reordered by accident, and this is where that safety comes from.
        """
        missing = [name for name in self.spec.names if name not in frame.columns]
        if missing:
            raise ModelError(
                f"the frame is missing feature(s) {', '.join(missing)}; the spec declares "
                f"{', '.join(self.spec.names)}"
            )
        rows = len(frame)
        blocks: list[np.ndarray] = []
        report = Scored(probability=np.empty(0))
        imputed_mask = np.zeros(rows, dtype=bool)

        for feature in self.spec.features:
            if feature.kind == "numeric":
                values = pd.to_numeric(frame[feature.name], errors="coerce").to_numpy(np.float64)
                holes = ~np.isfinite(values)
                if holes.any():
                    report.imputed_cells += int(holes.sum())
                    imputed_mask |= holes
                    values = np.where(holes, self.means.get(feature.name, 0.0), values)
                scale = self.scales.get(feature.name, 1.0) or 1.0
                blocks.append(((values - self.means.get(feature.name, 0.0)) / scale)[:, None])
            else:
                labels = frame[feature.name].astype(str).to_numpy()
                known = np.isin(labels, np.array(feature.vocabulary, dtype=object).astype(str))
                report.unknown_categories += int((~known).sum())
                one_hot = np.zeros((rows, len(feature.vocabulary)), dtype=np.float64)
                for index, category in enumerate(feature.vocabulary):
                    one_hot[:, index] = (labels == category).astype(np.float64)
                blocks.append(one_hot)

        report.imputed_rows = int(imputed_mask.sum())
        matrix = np.hstack(blocks) if blocks else np.empty((rows, 0))
        return matrix, report

    # ----------------------------------------------------------------- scoring

    def score(self, frame: pd.DataFrame) -> Scored:
        matrix, report = self.design(frame)
        if matrix.shape[1] != len(self.coefficients):
            raise ModelError(
                f"this model was fitted on {len(self.coefficients)} column(s) and the frame "
                f"produced {matrix.shape[1]}. The spec changed after the model was fitted."
            )
        logit = matrix @ self.coefficients + self.intercept
        report.probability = 1.0 / (1.0 + np.exp(-logit))
        return report

    def score_matrix(self, matrix: np.ndarray) -> np.ndarray:
        """Score an already-built design matrix. Used by the attribution, which builds hybrids."""
        logit = matrix @ self.coefficients + self.intercept
        return 1.0 / (1.0 + np.exp(-logit))

    def to_json(self) -> dict:
        return {
            "name": self.spec.name,
            "features": list(self.spec.names),
            "design_columns": list(self.columns),
            "threshold": self.threshold,
            "training_rows": self.training_rows,
            "training_auc": round(self.training_auc, 4),
            "alert_rate": round(self.alert_rate, 4),
            "notes": self.notes,
        }


def _design_columns(spec: ModelSpec) -> tuple[str, ...]:
    names: list[str] = []
    for feature in spec.features:
        if feature.kind == "numeric":
            names.append(feature.name)
        else:
            names.extend(f"{feature.name}={category}" for category in feature.vocabulary)
    return tuple(names)


def train(frame: pd.DataFrame, labels: np.ndarray, spec: ModelSpec, *,
          target_alert_rate: float = 0.05, seed: int = 20260818) -> Model:
    """Fit the model on an honest training set and pick the operating point.

    The fit is scikit-learn's `LogisticRegression` with a fixed solver and seed, so the coefficients
    are the same on every machine. That determinism is not fussiness: every impact number in the
    README is a difference between two scores from this model, and a model that moved between runs
    would make those differences unreproducible and therefore worthless.
    """
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
    except ImportError as exc:  # pragma: no cover - declared dependency
        raise ModelError(f"training needs scikit-learn: {exc}") from exc

    if len(frame) != len(labels):
        raise ModelError(f"{len(frame)} row(s) of features against {len(labels)} label(s)")
    if len(np.unique(labels)) < 2:
        raise ModelError("the training labels are all one class, so nothing can be learned")

    means, scales = {}, {}
    for feature in spec.features:
        if feature.kind != "numeric":
            continue
        values = pd.to_numeric(frame[feature.name], errors="coerce").to_numpy(np.float64)
        finite = values[np.isfinite(values)]
        means[feature.name] = float(finite.mean()) if len(finite) else 0.0
        deviation = float(finite.std()) if len(finite) else 1.0
        scales[feature.name] = deviation if deviation > 0 else 1.0

    shell = Model(spec=spec, coefficients=np.zeros(0), intercept=0.0, means=means, scales=scales,
                  columns=_design_columns(spec))
    matrix, report = shell.design(frame)

    estimator = LogisticRegression(max_iter=2000, solver="lbfgs", C=1.0, random_state=seed)
    estimator.fit(matrix, labels)
    coefficients = estimator.coef_[0].astype(np.float64)
    intercept = float(estimator.intercept_[0])

    probability = 1.0 / (1.0 + np.exp(-(matrix @ coefficients + intercept)))
    # What the operating point *would* be if it were chosen from a target alert rate: the score at
    # which the top `target_alert_rate` of the training set fires. Reported, not used.
    calibrated = float(np.quantile(probability, 1.0 - target_alert_rate))
    calibrated = min(max(calibrated, 1e-6), 1 - 1e-6)
    threshold = spec.threshold

    return Model(
        spec=spec,
        coefficients=coefficients,
        intercept=intercept,
        means=means,
        scales=scales,
        threshold=threshold,
        columns=_design_columns(spec),
        training_rows=int(len(frame)),
        training_auc=float(roc_auc_score(labels, probability)),
        alert_rate=float((probability >= threshold).mean()),
        notes={
            "imputed_cells_at_fit": report.imputed_cells,
            "unknown_categories_at_fit": report.unknown_categories,
            "target_alert_rate": target_alert_rate,
            "calibrated_threshold": round(calibrated, 6),
            "declared_threshold": round(threshold, 6),
            "threshold_source": "spec",
            "seed": seed,
        },
    )


def auc(labels: np.ndarray, probability: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, probability))
