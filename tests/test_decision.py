"""Economics, thresholds and the decision rule.

These are the tests that matter most in this repository. A ranking bug shows up
as a worse metric; a decision bug shows up as money.
"""

from __future__ import annotations

import numpy as np
import pytest

from propensity.calibration import calibration_report
from propensity.decision import (
    Economics,
    compare_policies,
    evaluate_threshold,
    f1_optimal_threshold,
    optimal_threshold,
    sweep,
)


# -- economics ------------------------------------------------------------


def test_breakeven_is_cost_over_value():
    """Contacting a lead is worth it when p*v > c, i.e. p > c/v. That is the
    entire derivation and everything else depends on it."""
    assert Economics(1200, 40).breakeven_probability == pytest.approx(1 / 30)
    assert Economics(500, 250).breakeven_probability == pytest.approx(0.5)


def test_free_contact_means_contact_everyone():
    assert Economics(1000, 0).breakeven_probability == 0.0


@pytest.mark.parametrize(
    "value,cost,match",
    [
        (0, 10, "value_per_conversion must be positive"),
        (-100, 10, "value_per_conversion must be positive"),
        (1000, -5, "cost_per_contact must be non-negative"),
        (100, 100, "no lead is ever worth contacting"),
        (100, 150, "no lead is ever worth contacting"),
    ],
)
def test_impossible_economics_are_rejected(value, cost, match):
    with pytest.raises(ValueError, match=match):
        Economics(value, cost)


# -- profit arithmetic ----------------------------------------------------


def test_profit_counts_realised_conversions_not_predicted_ones():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.7, 0.1])
    economics = Economics(1000, 100)

    decision = evaluate_threshold(y, p, 0.5, economics)
    # Three contacted, two of whom actually converted.
    assert decision.contacted == 3
    assert decision.converters_reached == 2
    assert decision.profit == pytest.approx(2 * 1000 - 3 * 100)


def test_contacting_nobody_earns_nothing():
    y = np.array([1, 0, 1])
    p = np.array([0.4, 0.3, 0.2])
    decision = evaluate_threshold(y, p, 0.99, Economics(1000, 100))
    assert decision.contacted == 0
    assert decision.profit == 0.0
    assert np.isnan(decision.precision)


def test_precision_and_recall_are_reported_at_the_threshold():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.1])
    decision = evaluate_threshold(y, p, 0.5, Economics(1000, 100))
    assert decision.precision == pytest.approx(0.5)
    assert decision.recall == pytest.approx(0.5)


# -- the central claim ----------------------------------------------------


@pytest.fixture(scope="module")
def scores():
    """A calibrated-ish score distribution with a realistic base rate."""
    rng = np.random.default_rng(7)
    p = rng.beta(1.6, 14.0, 4000)
    y = rng.binomial(1, p)
    return y, p


def test_breakeven_threshold_moves_with_the_economics(scores):
    y, p = scores
    cheap = compare_policies(y, p, Economics(1200, 60))
    expensive = compare_policies(y, p, Economics(1200, 300))

    cheap_breakeven = next(d for d in cheap if d.label.startswith("breakeven"))
    dear_breakeven = next(d for d in expensive if d.label.startswith("breakeven"))

    assert dear_breakeven.threshold > cheap_breakeven.threshold
    assert dear_breakeven.contacted < cheap_breakeven.contacted


def test_the_f1_threshold_is_blind_to_the_economics(scores):
    """The argument against optimising F1, in one assertion.

    F1 weights precision and recall equally - a statement about the economics
    that is made without reference to them, and so cannot respond when they
    change. Quintupling the cost of a contact moves it not at all.
    """
    y, p = scores
    cheap = f1_optimal_threshold(y, p, Economics(1200, 60)).threshold
    expensive = f1_optimal_threshold(y, p, Economics(1200, 300)).threshold
    assert cheap == pytest.approx(expensive)


def test_breakeven_beats_f1_when_contacts_are_expensive(scores):
    """Where the blindness costs real money."""
    y, p = scores
    economics = Economics(1200, 300)
    policies = {d.label.split(" (")[0]: d for d in compare_policies(y, p, economics)}
    assert policies["breakeven"].profit > policies["F1-optimal"].profit


def test_breakeven_approaches_the_oracle_on_calibrated_scores(scores):
    """If the probabilities mean what they say, the derived rule is close to the
    best any threshold could have done. Divergence here is a calibration alarm,
    not a threshold-tuning problem."""
    y, p = scores
    assert calibration_report(y, p).expected_calibration_error < 0.02

    economics = Economics(1200, 150)
    policies = {d.label.split(" (")[0]: d for d in compare_policies(y, p, economics)}
    breakeven, oracle = policies["breakeven"], policies["best possible"]
    assert breakeven.profit >= 0.90 * oracle.profit


def test_the_oracle_is_an_upper_bound(scores):
    y, p = scores
    economics = Economics(1200, 150)
    best = optimal_threshold(y, p, economics)
    assert all(d.profit <= best.profit + 1e-9 for d in sweep(y, p, economics))


def test_a_default_half_threshold_contacts_almost_nobody(scores):
    """The reason 0.5 is the wrong default under class imbalance: almost no
    score reaches it, so the model is effectively switched off."""
    y, p = scores
    policies = {d.label: d for d in compare_policies(y, p, Economics(1200, 150))}
    half = policies["threshold 0.5"]
    everyone = policies["contact everyone"]
    assert half.contacted < 0.01 * everyone.contacted


def test_contacting_everyone_loses_money_when_contacts_are_dear(scores):
    y, p = scores
    policies = {d.label: d for d in compare_policies(y, p, Economics(1200, 300))}
    assert policies["contact everyone"].profit < 0
