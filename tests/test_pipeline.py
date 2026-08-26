"""Data generation, the pipeline, metrics and calibration."""

from __future__ import annotations

import numpy as np
import pytest

from propensity.calibration import calibration_report
from propensity.data import generate, time_split
from propensity.evaluation import evaluate, gains_table, lift_at_k, recall_at_k
from propensity.model import build_model, train


@pytest.fixture(scope="module")
def data():
    return generate(6000)


@pytest.fixture(scope="module")
def split(data):
    return time_split(data, holdout_months=3)


@pytest.fixture(scope="module")
def model(split):
    return train(*split)


# -- data -----------------------------------------------------------------


def test_generation_is_reproducible():
    a, b = generate(500, seed=11), generate(500, seed=11)
    assert np.array_equal(a.y, b.y)
    assert np.array_equal(a.X.astype(str), b.X.astype(str))


def test_different_seeds_differ():
    assert not np.array_equal(generate(500, seed=1).y, generate(500, seed=2).y)


def test_the_target_is_imbalanced(data):
    """Accuracy is useless here, which is the reason PR-AUC leads the report."""
    assert 0.03 < data.base_rate < 0.25


def test_company_size_is_missing_and_not_at_random(data):
    """Self-serve signups skip the field more often, so the missingness itself
    predicts - which is why the imputer adds an indicator."""
    size = data.X[:, 0].astype(float)
    plan = data.X[:, len(data.numeric_names) + 2]
    missing = np.isnan(size)

    assert 0.05 < missing.mean() < 0.35
    self_serve_rate = missing[plan == "self_serve"].mean()
    other_rate = missing[plan != "self_serve"].mean()
    assert self_serve_rate > other_rate * 2


def test_conversion_drifts_across_the_year(data):
    """The drift that makes a temporal split the honest default."""
    channel = data.X[:, len(data.numeric_names)]
    paid = channel == "paid_search"
    early = data.y[paid & (data.month < 3)].mean()
    late = data.y[paid & (data.month >= 9)].mean()
    assert early > late, "paid search should degrade over the year"


def test_noise_features_are_uncorrelated_with_the_target(data):
    for name in ("noise_a", "noise_d", "noise_e"):
        column = data.X[:, data.numeric_names.index(name)].astype(float)
        assert abs(np.corrcoef(column, data.y)[0, 1]) < 0.06


# -- splitting ------------------------------------------------------------


def test_time_split_is_chronological(split):
    train_data, test_data = split
    assert train_data.month.max() < test_data.month.min()


def test_time_split_partitions_every_row(data, split):
    train_data, test_data = split
    assert train_data.n_samples + test_data.n_samples == data.n_samples


@pytest.mark.parametrize("months", [0, 12, 13, -1])
def test_invalid_holdout_is_rejected(data, months):
    with pytest.raises(ValueError, match="holdout_months"):
        time_split(data, holdout_months=months)


# -- pipeline -------------------------------------------------------------


def test_model_beats_random_ranking(model):
    metrics = evaluate(model.y_test, model.probabilities)
    assert metrics.roc_auc > 0.65
    assert metrics.pr_auc > metrics.base_rate * 1.5


def test_probabilities_are_probabilities(model):
    assert model.probabilities.min() >= 0.0
    assert model.probabilities.max() <= 1.0


def test_preprocessing_lives_inside_the_pipeline(split):
    """If the imputer were fitted outside, it would have seen holdout values.
    Asserting the structure is cheaper than trying to detect the leak later."""
    pipeline = build_model(split[0])
    assert pipeline.steps[0][0] == "preprocess"

    transformers = {name: transformer for name, transformer, _cols in pipeline.named_steps["preprocess"].transformers}
    assert "impute" in transformers["numeric"].named_steps
    assert transformers["numeric"].named_steps["impute"].add_indicator, "missingness must be recorded, not filled away"


def test_unseen_category_does_not_crash(split):
    """A country that never appeared in training must route to the infrequent
    bucket rather than raising in production."""
    train_data, test_data = split
    pipeline = build_model(train_data)
    pipeline.fit(train_data.X, train_data.y)

    mutated = test_data.X.copy()
    mutated[:, len(test_data.numeric_names) + 3] = "ATLANTIS"
    assert pipeline.predict_proba(mutated).shape == (len(mutated), 2)


def test_missing_values_survive_the_pipeline(split):
    train_data, _ = split
    assert np.isnan(train_data.X[:, 0].astype(float)).any()
    pipeline = build_model(train_data)
    pipeline.fit(train_data.X, train_data.y)  # must not raise


def test_unknown_model_kind_is_rejected(split):
    with pytest.raises(ValueError, match="unknown model"):
        build_model(split[0], kind="telepathy")


# -- metrics --------------------------------------------------------------


def test_lift_of_a_perfect_ranking_is_the_maximum_possible():
    y = np.array([1] * 10 + [0] * 90)
    p = np.linspace(1.0, 0.0, 100)
    # Top decile is entirely converters: precision 1.0 against a 0.1 base rate.
    assert lift_at_k(y, p, 0.10) == pytest.approx(10.0)


def test_lift_of_a_random_ranking_is_about_one():
    rng = np.random.default_rng(3)
    y = rng.binomial(1, 0.1, 5000)
    assert lift_at_k(y, rng.random(5000), 0.2) == pytest.approx(1.0, abs=0.25)


def test_recall_at_k_captures_share_of_converters():
    y = np.array([1] * 10 + [0] * 90)
    p = np.linspace(1.0, 0.0, 100)
    assert recall_at_k(y, p, 0.10) == pytest.approx(1.0)


def test_pr_auc_baseline_is_the_base_rate(model):
    """Unlike ROC-AUC, whose baseline is always 0.5, so the raw PR-AUC number
    is meaningless without it."""
    metrics = evaluate(model.y_test, model.probabilities)
    assert metrics.pr_auc_over_baseline == pytest.approx(metrics.pr_auc / metrics.base_rate)


def test_gains_table_is_monotone_in_recall(model):
    rows = gains_table(model.y_test, model.probabilities)
    recalls = [r["cumulative_recall"] for r in rows]
    assert recalls == sorted(recalls)
    assert recalls[-1] == pytest.approx(1.0)


@pytest.mark.parametrize("k", [0, -0.1, 1.5])
def test_invalid_k_is_rejected(k):
    with pytest.raises(ValueError, match="k must be in"):
        lift_at_k(np.array([1, 0]), np.array([0.5, 0.4]), k)


# -- calibration ----------------------------------------------------------


def test_perfectly_calibrated_scores_have_near_zero_error():
    rng = np.random.default_rng(5)
    p = rng.uniform(0.01, 0.9, 40_000)
    y = rng.binomial(1, p)
    assert calibration_report(y, p).expected_calibration_error < 0.015


def test_systematically_overconfident_scores_are_caught():
    """The failure ranking metrics cannot see: doubling every probability
    leaves AUC untouched and makes every expected-value calculation wrong."""
    rng = np.random.default_rng(5)
    p = rng.uniform(0.01, 0.45, 20_000)
    y = rng.binomial(1, p)
    inflated = np.clip(p * 2, 0, 1)

    honest = calibration_report(y, p).expected_calibration_error
    broken = calibration_report(y, inflated).expected_calibration_error
    assert broken > honest * 5


def test_calibration_is_invisible_to_ranking_metrics():
    rng = np.random.default_rng(5)
    p = rng.uniform(0.01, 0.45, 20_000)
    y = rng.binomial(1, p)
    inflated = np.clip(p * 2, 0, 1)
    # A monotone transform cannot change the ordering, so AUC is identical.
    assert evaluate(y, p).roc_auc == pytest.approx(evaluate(y, inflated).roc_auc, abs=1e-9)


def test_bins_partition_the_predictions(model):
    report = calibration_report(model.y_test, model.probabilities, n_bins=10)
    assert sum(b.count for b in report.bins) == len(model.probabilities)


def test_quantile_bins_are_roughly_equal_sized(model):
    report = calibration_report(model.y_test, model.probabilities, n_bins=10, strategy="quantile")
    counts = [b.count for b in report.bins if b.count]
    assert max(counts) - min(counts) <= max(counts) * 0.25


@pytest.mark.parametrize("bad", [1, 0, -3])
def test_too_few_bins_is_rejected(model, bad):
    with pytest.raises(ValueError, match="n_bins"):
        calibration_report(model.y_test, model.probabilities, n_bins=bad)


def test_unknown_binning_strategy_is_rejected(model):
    with pytest.raises(ValueError, match="unknown strategy"):
        calibration_report(model.y_test, model.probabilities, strategy="telepathy")
