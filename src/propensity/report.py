"""Generating a model card.

A model card is the document that stops a model being used for something it was
never evaluated on. It records what the thing was trained on, how it performs,
where it fails, and what decision it is licensed to support.

Generated rather than written, so it cannot drift away from the model it
describes. A hand-written card is accurate exactly once.
"""

from __future__ import annotations

from datetime import date

from .calibration import CalibrationReport
from .data import Dataset
from .decision import Decision, Economics, format_policies
from .evaluation import RankingMetrics, gains_table
from .model import TrainedModel


def model_card(
    model: TrainedModel,
    metrics: RankingMetrics,
    calibration: CalibrationReport,
    policies: list[Decision],
    economics: Economics,
    train_data: Dataset,
    test_data: Dataset,
    *,
    generated_on: date | None = None,
) -> str:
    stamp = (generated_on or date.today()).isoformat()
    breakeven = next((p for p in policies if p.label.startswith("breakeven")), None)
    oracle = next((p for p in policies if "oracle" in p.label), None)
    naive = next((p for p in policies if p.label == "threshold 0.5"), None)

    captured = ""
    if breakeven and oracle and oracle.profit:
        captured = f"{breakeven.profit / oracle.profit:.1%}"

    gains = gains_table(model.y_test, model.probabilities)

    lines = [
        "# Model card - lead propensity",
        "",
        f"Generated {stamp} by `propensity card`. Do not edit by hand.",
        "",
        "## What it does",
        "",
        "Scores an inbound lead with the probability it converts, so a sales team",
        "can work the list in the order that makes money rather than the order it",
        "arrived in.",
        "",
        "## Training data",
        "",
        f"- Synthetic lead dataset, {train_data.n_samples + test_data.n_samples:,} rows",
        f"- {len(train_data.feature_names)} features: {len(train_data.numeric_names)} numeric, {len(train_data.categorical_names)} categorical",
        f"- Split by arrival month, not at random: {train_data.n_samples:,} train, {test_data.n_samples:,} holdout",
        f"- Conversion rate {train_data.base_rate:.1%} in training, {test_data.base_rate:.1%} in holdout",
        "",
        "The split is temporal because the data contains drift by acquisition",
        "channel. A random split would let the model learn from the period it is",
        "being scored on.",
        "",
        "## Model",
        "",
        f"- `{model.kind}` inside a scikit-learn pipeline",
        "- Median imputation with a missingness indicator, because company size is",
        "  absent more often for self-serve signups and that absence is predictive",
        "- Rare categories grouped below 1% frequency; unseen values route there at",
        "  inference rather than raising",
        "",
        "## Performance on the holdout period",
        "",
        "| metric | value | note |",
        "| --- | ---: | --- |",
        f"| PR-AUC | {metrics.pr_auc:.3f} | baseline is the base rate, {metrics.base_rate:.3f} |",
        f"| PR-AUC vs baseline | {metrics.pr_auc_over_baseline:.2f}x | the number that matters under imbalance |",
        f"| ROC-AUC | {metrics.roc_auc:.3f} | reported, but flattering at this base rate |",
        f"| Brier score | {metrics.brier:.4f} | lower is better |",
        f"| Lift @ top 10% | {metrics.lift_at_10:.2f}x | vs contacting at random |",
        f"| Recall @ top 10% | {metrics.recall_at_10:.3f} | share of all converters captured |",
        "",
        "## Calibration",
        "",
        f"- Expected calibration error **{calibration.expected_calibration_error:.4f}**",
        f"- Maximum bin gap {calibration.max_calibration_error:.4f}",
        "",
        "```",
        calibration.curve(),
        "```",
        "",
        "Calibration is a precondition for the decision rule below, not a nicety:",
        "the threshold is a probability, so it is only meaningful if the scores are",
        "probabilities.",
        "",
        "## Cumulative gains",
        "",
        "| decile | contacted | converters | precision | cumulative recall | lift |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in gains[:5]:
        lines.append(
            f"| {row['decile']} | {row['contacted']:,} | {row['converters']:,} | "
            f"{row['precision']:.3f} | {row['cumulative_recall']:.3f} | {row['lift']:.2f}x |"
        )

    lines += [
        "",
        "## Decision rule",
        "",
        f"Economics: a conversion is worth {economics.value_per_conversion:,.0f}, a contact costs "
        f"{economics.cost_per_contact:,.0f}, so the breakeven probability is "
        f"**{economics.breakeven_probability:.4f}**.",
        "",
        "```",
        format_policies(policies),
        "```",
        "",
    ]

    if breakeven and naive:
        lines += [
            f"The deployable breakeven rule returns {breakeven.profit:,.0f} against "
            f"{naive.profit:,.0f} for a 0.5 threshold"
            + (f", capturing {captured} of what a perfectly chosen threshold would have made." if captured else "."),
            "",
        ]

    lines += [
        "## Limitations",
        "",
        "- Trained on synthetic data. The generating process is known, which makes",
        "  every number here reproducible and none of them evidence about real leads.",
        "- The oracle threshold is chosen using holdout outcomes. It is an upper",
        "  bound, not a deployable policy.",
        "- Economics are treated as constant per lead. Real contract values vary,",
        "  and a per-lead value estimate would change the threshold per lead.",
        "- Drift is present by construction. In production the temporal holdout",
        "  should be refreshed and the calibration re-checked on a schedule.",
        "",
        "## Not licensed for",
        "",
        "- Decisions about individuals outside a sales-prioritisation context",
        "- Any use where the cost of a false positive falls on the person scored",
        "  rather than on the business",
    ]

    return "\n".join(lines) + "\n"
