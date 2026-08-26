"""Whether the probabilities mean anything.

A model can rank perfectly and still be useless for deciding anything. If it
says 0.9 for leads that convert 40% of the time, the ordering is fine and every
expected-value calculation built on it is wrong - which matters the moment
someone multiplies that number by a contract value.

Ranking metrics cannot see this. AUC is invariant to any monotone transform of
the scores, so a model whose probabilities are uniformly twice what they should
be has identical AUC and unusable output.

Two things are measured here:

**Brier score** - mean squared error of the probabilities. Proper, but it mixes
calibration and discrimination together, so a low Brier does not by itself prove
calibration.

**Expected calibration error** - bin the predictions, compare the mean predicted
probability in each bin to the observed frequency, and average the gaps
weighted by bin size. This is the one that answers "when it says 0.3, does it
happen 30% of the time?"

Gradient boosters are usually over-confident at the extremes, and the standard
repair is a second model mapping scores to probabilities: Platt scaling
(sigmoid) or isotonic regression. Isotonic is more flexible and needs more
data; below a few thousand calibration samples it overfits and sigmoid wins.

The calibrator must be fitted on data the base model did not train on, or it
learns to correct in-sample over-confidence that does not exist out of sample.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    lower: float
    upper: float
    count: int
    mean_predicted: float
    observed_frequency: float

    @property
    def gap(self) -> float:
        return abs(self.mean_predicted - self.observed_frequency)


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    bins: tuple[CalibrationBin, ...]
    expected_calibration_error: float
    max_calibration_error: float
    brier: float

    def curve(self) -> str:
        """A reliability curve in text, because a picture in a README is a
        picture nobody can diff."""
        lines = [
            f"{'bin':>12} {'n':>6} {'predicted':>10} {'observed':>9} {'gap':>7}",
            "-" * 48,
        ]
        for b in self.bins:
            if not b.count:
                continue
            lines.append(
                f"{b.lower:>5.2f}-{b.upper:<5.2f} {b.count:>6} "
                f"{b.mean_predicted:>10.3f} {b.observed_frequency:>9.3f} {b.gap:>7.3f}"
            )
        return "\n".join(lines)


def calibration_report(
    y_true: np.ndarray, y_prob: np.ndarray, *, n_bins: int = 10, strategy: str = "quantile"
) -> CalibrationReport:
    """Bin predictions and compare predicted against observed frequency.

    ``strategy="quantile"`` puts equal counts in each bin, which is the right
    default for a skewed score distribution: uniform-width bins leave the top
    ones nearly empty, and an ECE computed over three samples is noise.
    """
    if n_bins < 2:
        raise ValueError(f"n_bins must be at least 2, got {n_bins}")
    if strategy not in ("quantile", "uniform"):
        raise ValueError(f"unknown strategy {strategy!r}; expected 'quantile' or 'uniform'")

    if strategy == "quantile":
        edges = np.unique(np.quantile(y_prob, np.linspace(0, 1, n_bins + 1)))
        # Degenerate score distributions collapse the quantiles; fall back
        # rather than emitting a single meaningless bin.
        if len(edges) < 3:
            edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)

    edges[0] = min(edges[0], float(y_prob.min()))
    edges[-1] = max(edges[-1], float(y_prob.max())) + 1e-12

    bins: list[CalibrationBin] = []
    weighted_gap = 0.0
    max_gap = 0.0
    total = len(y_prob)

    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= lower) & (y_prob < upper)
        count = int(mask.sum())
        if not count:
            bins.append(CalibrationBin(float(lower), float(upper), 0, float("nan"), float("nan")))
            continue

        predicted = float(y_prob[mask].mean())
        observed = float(y_true[mask].mean())
        gap = abs(predicted - observed)
        weighted_gap += (count / total) * gap
        max_gap = max(max_gap, gap)
        bins.append(CalibrationBin(float(lower), float(upper), count, predicted, observed))

    return CalibrationReport(
        bins=tuple(bins),
        expected_calibration_error=weighted_gap,
        max_calibration_error=max_gap,
        brier=float(brier_score_loss(y_true, y_prob)),
    )


def calibrate(
    pipeline: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    *,
    method: str = "isotonic",
    cv: int = 5,
) -> CalibratedClassifierCV:
    """Wrap a pipeline in a cross-validated calibrator.

    ``CalibratedClassifierCV`` refits the base estimator on each fold and fits
    the calibrator on that fold's held-out part, so the mapping is always
    learned from predictions the base model has not seen.

    Use ``method="sigmoid"`` when calibration data is scarce - isotonic is
    non-parametric and will happily overfit a few hundred samples.
    """
    if method not in ("isotonic", "sigmoid"):
        raise ValueError(f"unknown method {method!r}; expected 'isotonic' or 'sigmoid'")

    calibrated = CalibratedClassifierCV(pipeline, method=method, cv=cv)
    calibrated.fit(X, y)
    return calibrated
