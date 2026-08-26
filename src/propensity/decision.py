"""Turning a probability into a decision.

A propensity model does not produce value. A *decision rule* built on it does,
and the rule needs a threshold: contact this lead, skip that one. Most write-ups
stop at 0.5, or optimise F1, and both are arbitrary with respect to the actual
question.

The right threshold falls out of the economics. Contacting a lead costs `c`.
Converting one is worth `v`. Contacting a lead with conversion probability `p`
has expected value `p·v - c`, which is positive exactly when

    p > c / v

That is the breakeven probability, and it is the whole derivation. At a
US$40 cost and US$1,200 value the threshold is 0.033 - nowhere near 0.5. With a
six percent base rate, a 0.5 threshold contacts almost nobody and leaves most of
the available margin on the table.

**This is why calibration matters.** The rule `p > c/v` is only correct if `p`
means what it says. Run it on an uncalibrated model and the threshold is applied
to a number that is not a probability, so the decision is wrong in a direction
nobody can see from the AUC. The breakeven rule and the empirically optimal
threshold converging is direct evidence the probabilities are trustworthy;
their diverging is direct evidence they are not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Economics:
    """What a contact costs and a conversion is worth, in the same currency."""

    value_per_conversion: float
    cost_per_contact: float

    def __post_init__(self) -> None:
        if self.value_per_conversion <= 0:
            raise ValueError(f"value_per_conversion must be positive, got {self.value_per_conversion}")
        if self.cost_per_contact < 0:
            raise ValueError(f"cost_per_contact must be non-negative, got {self.cost_per_contact}")
        if self.cost_per_contact >= self.value_per_conversion:
            raise ValueError(
                "cost_per_contact must be below value_per_conversion, or no lead is ever worth contacting"
            )

    @property
    def breakeven_probability(self) -> float:
        """Contact a lead exactly when its conversion probability exceeds this."""
        return self.cost_per_contact / self.value_per_conversion


@dataclass(frozen=True, slots=True)
class Decision:
    """What one threshold does on a holdout set."""

    label: str
    threshold: float
    contacted: int
    converters_reached: int
    total_converters: int
    profit: float

    @property
    def precision(self) -> float:
        return self.converters_reached / self.contacted if self.contacted else float("nan")

    @property
    def recall(self) -> float:
        return self.converters_reached / self.total_converters if self.total_converters else float("nan")

    @property
    def profit_per_contact(self) -> float:
        return self.profit / self.contacted if self.contacted else float("nan")

    def row(self) -> str:
        return (
            f"{self.label:<26} {self.threshold:>9.4f} {self.contacted:>10,} "
            f"{self.precision:>10.3f} {self.recall:>8.3f} {self.profit:>13,.0f}"
        )


def evaluate_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    economics: Economics,
    *,
    label: str = "",
) -> Decision:
    """Realised profit from contacting everyone at or above ``threshold``.

    Realised rather than expected: this counts who actually converted in the
    holdout, so it does not inherit the model's own optimism.
    """
    contacted_mask = y_prob >= threshold
    contacted = int(contacted_mask.sum())
    reached = int(y_true[contacted_mask].sum())

    return Decision(
        label=label or f"threshold {threshold:.4f}",
        threshold=float(threshold),
        contacted=contacted,
        converters_reached=reached,
        total_converters=int(y_true.sum()),
        profit=reached * economics.value_per_conversion - contacted * economics.cost_per_contact,
    )


def sweep(
    y_true: np.ndarray, y_prob: np.ndarray, economics: Economics, *, n_thresholds: int = 300
) -> list[Decision]:
    """Profit across the whole threshold range."""
    lo, hi = float(y_prob.min()), float(y_prob.max())
    grid = np.linspace(lo, hi, n_thresholds)
    return [evaluate_threshold(y_true, y_prob, t, economics) for t in grid]


def optimal_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, economics: Economics, *, n_thresholds: int = 300
) -> Decision:
    """The profit-maximising threshold on this holdout.

    An oracle: it is chosen with knowledge of the outcomes, so it is an upper
    bound rather than a rule you could have deployed. Its value is as a
    yardstick - how much did the deployable rule leave behind?
    """
    decisions = sweep(y_true, y_prob, economics, n_thresholds=n_thresholds)
    best = max(decisions, key=lambda d: d.profit)
    return Decision(
        label="best possible (oracle)",
        threshold=best.threshold,
        contacted=best.contacted,
        converters_reached=best.converters_reached,
        total_converters=best.total_converters,
        profit=best.profit,
    )


def f1_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray, economics: Economics) -> Decision:
    """The threshold maximising F1 - the common default, shown for comparison.

    F1 weights precision and recall equally, which is a statement about the
    economics that is almost never true and never checked.
    """
    grid = np.linspace(float(y_prob.min()), float(y_prob.max()), 300)
    best_f1, best_t = -1.0, grid[0]
    for t in grid:
        predicted = y_prob >= t
        tp = float((predicted & (y_true == 1)).sum())
        if tp == 0:
            continue
        precision = tp / predicted.sum()
        recall = tp / y_true.sum()
        f1 = 2 * precision * recall / (precision + recall)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return evaluate_threshold(y_true, y_prob, best_t, economics, label="F1-optimal")


def compare_policies(
    y_true: np.ndarray, y_prob: np.ndarray, economics: Economics
) -> list[Decision]:
    """The policies worth putting side by side."""
    return [
        evaluate_threshold(y_true, y_prob, 0.0, economics, label="contact everyone"),
        evaluate_threshold(y_true, y_prob, 0.5, economics, label="threshold 0.5"),
        f1_optimal_threshold(y_true, y_prob, economics),
        evaluate_threshold(
            y_true,
            y_prob,
            economics.breakeven_probability,
            economics,
            label="breakeven (deployable)",
        ),
        optimal_threshold(y_true, y_prob, economics),
    ]


def format_policies(decisions: list[Decision]) -> str:
    header = (
        f"{'policy':<26} {'threshold':>9} {'contacted':>10} "
        f"{'precision':>10} {'recall':>8} {'profit':>13}"
    )
    lines = [header, "-" * len(header)]
    lines.extend(d.row() for d in decisions)
    return "\n".join(lines)
