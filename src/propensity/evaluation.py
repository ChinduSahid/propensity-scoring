"""Ranking and probability quality.

Why PR-AUC leads and ROC-AUC follows
------------------------------------
At a six percent base rate, ROC-AUC is comfortable and misleading. Its false
positive rate has the whole negative class in the denominator - about 94% of
the data - so adding a few hundred false positives barely moves it. The number
stays reassuringly high while the shortlist you actually hand to a sales team
fills up with people who will never convert.

Precision-recall uses no true negatives at all, so it degrades exactly when the
shortlist degrades. Its baseline is the base rate rather than 0.5, which is why
a PR-AUC of 0.25 can be a strong model where a ROC-AUC of 0.75 is mediocre.

Both are reported. PR-AUC is the one to argue about.

Lift is the number a commercial stakeholder understands: contact the top decile
and convert *this many times* more than contacting at random.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


@dataclass(frozen=True, slots=True)
class RankingMetrics:
    pr_auc: float
    roc_auc: float
    brier: float
    base_rate: float
    lift_at_10: float
    lift_at_20: float
    recall_at_10: float

    @property
    def pr_auc_over_baseline(self) -> float:
        """How many times better than random. PR-AUC's baseline is the base rate,
        so the raw number means nothing without it."""
        return self.pr_auc / self.base_rate if self.base_rate else float("nan")


def lift_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: float) -> float:
    """Conversion rate in the top ``k`` fraction, relative to the base rate."""
    if not 0 < k <= 1:
        raise ValueError(f"k must be in (0, 1], got {k}")
    base = y_true.mean()
    if base == 0:
        return float("nan")

    n = max(1, int(round(len(y_true) * k)))
    top = np.argsort(-y_prob, kind="stable")[:n]
    return float(y_true[top].mean() / base)


def recall_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: float) -> float:
    """Share of all converters captured in the top ``k`` fraction."""
    total = y_true.sum()
    if total == 0:
        return float("nan")
    n = max(1, int(round(len(y_true) * k)))
    top = np.argsort(-y_prob, kind="stable")[:n]
    return float(y_true[top].sum() / total)


def evaluate(y_true: np.ndarray, y_prob: np.ndarray) -> RankingMetrics:
    return RankingMetrics(
        pr_auc=float(average_precision_score(y_true, y_prob)),
        roc_auc=float(roc_auc_score(y_true, y_prob)),
        brier=float(brier_score_loss(y_true, y_prob)),
        base_rate=float(y_true.mean()),
        lift_at_10=lift_at_k(y_true, y_prob, 0.10),
        lift_at_20=lift_at_k(y_true, y_prob, 0.20),
        recall_at_10=recall_at_k(y_true, y_prob, 0.10),
    )


def gains_table(y_true: np.ndarray, y_prob: np.ndarray, *, deciles: int = 10) -> list[dict]:
    """Cumulative gains by decile of predicted score.

    The table a commercial team reads: contact the top decile and you reach
    this share of everyone who was ever going to convert.
    """
    order = np.argsort(-y_prob, kind="stable")
    y_sorted = y_true[order]
    total_positive = y_sorted.sum()
    n = len(y_sorted)

    rows: list[dict] = []
    for i in range(1, deciles + 1):
        cut = int(round(n * i / deciles))
        captured = int(y_sorted[:cut].sum())
        rows.append(
            {
                "decile": i,
                "contacted": cut,
                "converters": captured,
                "precision": captured / cut if cut else float("nan"),
                "cumulative_recall": captured / total_positive if total_positive else float("nan"),
                "lift": (captured / cut) / y_true.mean() if cut and y_true.mean() else float("nan"),
            }
        )
    return rows
