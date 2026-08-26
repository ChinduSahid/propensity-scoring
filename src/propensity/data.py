"""A synthetic lead dataset with the problems real ones have.

Generated rather than downloaded so the whole project runs in one command and
every number in the README is reproducible. It is built to contain the specific
difficulties that make propensity modelling more than a fit call:

**Class imbalance.** Roughly one lead in ten converts. Accuracy is therefore useless -
predicting "no" for everyone scores 94%.

**Temporal drift.** Conversion behaviour shifts across the twelve months of
history: paid search degrades, referral improves. This is why the split is by
time rather than at random. A random split lets the model learn from the future
and reports a score it will never reproduce in production.

**Non-linear structure.** The true signal includes an interaction (engagement
matters far more for large accounts) and a saturating effect of contact
attempts, so a linear baseline is beatable but not by magic.

**Missingness that is not at random.** Company size is missing more often for
self-serve signups, and that missingness is itself predictive - which is why
the pipeline records it rather than quietly imputing it away.

**Noise columns.** Six features with no relationship to the target, so feature
importance has a chance to embarrass itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SEED = 20260827

CHANNELS = ("paid_search", "organic", "referral", "email", "social", "events")
INDUSTRIES = ("software", "finance", "retail", "healthcare", "manufacturing", "education", "other")
PLANS = ("free_trial", "self_serve", "demo_request")

NUMERIC_FEATURES = (
    "company_size",
    "days_since_signup",
    "pages_viewed",
    "sessions",
    "email_opens",
    "email_clicks",
    "contact_attempts",
    "demo_minutes",
    "docs_read",
    "seats_requested",
    "noise_a",
    "noise_b",
    "noise_c",
    "noise_d",
    "noise_e",
    "noise_f",
)
CATEGORICAL_FEATURES = ("channel", "industry", "plan_interest", "country")
COUNTRIES = ("SG", "MY", "AU", "GB", "US", "ID")


@dataclass(frozen=True, slots=True)
class Dataset:
    """Features, target and the month each lead arrived."""

    X: np.ndarray
    y: np.ndarray
    month: np.ndarray
    numeric_names: tuple[str, ...]
    categorical_names: tuple[str, ...]

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.numeric_names + self.categorical_names

    @property
    def n_samples(self) -> int:
        return len(self.y)

    @property
    def base_rate(self) -> float:
        return float(self.y.mean())


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate(n_samples: int = 12_000, *, seed: int = SEED) -> Dataset:
    """Build the lead dataset.

    Returns an object array: numeric columns first, then categorical ones as
    strings, matching the order in ``NUMERIC_FEATURES`` and
    ``CATEGORICAL_FEATURES``.
    """
    rng = np.random.default_rng(seed)

    month = rng.integers(0, 12, size=n_samples)

    # -- behavioural features --------------------------------------------
    company_size = np.exp(rng.normal(3.4, 1.1, n_samples)).clip(1, 20_000)
    days_since_signup = rng.exponential(18, n_samples).clip(0, 365)
    sessions = rng.poisson(3.2, n_samples)
    pages_viewed = sessions * rng.poisson(4.0, n_samples) + rng.poisson(1.0, n_samples)
    email_opens = rng.poisson(2.4, n_samples)
    email_clicks = rng.binomial(np.maximum(email_opens, 0), 0.28)
    contact_attempts = rng.poisson(1.4, n_samples).clip(0, 12)
    demo_minutes = np.where(rng.random(n_samples) < 0.22, rng.gamma(3.0, 9.0, n_samples), 0.0)
    docs_read = rng.poisson(1.1, n_samples)
    seats_requested = np.where(rng.random(n_samples) < 0.35, rng.integers(1, 60, n_samples), 0)

    channel_idx = rng.choice(len(CHANNELS), n_samples, p=[0.26, 0.22, 0.14, 0.18, 0.14, 0.06])
    industry_idx = rng.choice(len(INDUSTRIES), n_samples)
    plan_idx = rng.choice(len(PLANS), n_samples, p=[0.45, 0.38, 0.17])
    country_idx = rng.choice(len(COUNTRIES), n_samples, p=[0.30, 0.18, 0.16, 0.14, 0.14, 0.08])

    # -- the true generating process --------------------------------------
    # Engagement drives conversion, but it matters more for larger accounts.
    engagement = (
        0.34 * np.log1p(pages_viewed)
        + 0.22 * np.log1p(email_clicks)
        + 0.18 * np.log1p(docs_read)
    )
    size_effect = 0.26 * (np.log1p(company_size) - 3.4)
    interaction = 0.55 * size_effect * engagement

    # Chasing a lead helps, with diminishing returns and eventual annoyance.
    # A tree can find the turning point; a linear model in these features cannot.
    contact_effect = 0.55 * np.log1p(contact_attempts) - 0.16 * contact_attempts**1.5

    # A demo only counts once it is long enough to have been a real conversation.
    demo_effect = np.where(demo_minutes > 20, 0.75, 0.0)

    # Recency: interest decays.
    recency = -0.019 * days_since_signup

    channel_lift = np.array([0.15, 0.0, 0.55, 0.10, -0.30, 0.45])[channel_idx]
    plan_lift = np.array([0.0, -0.25, 0.85])[plan_idx]

    # Drift: paid search degrades over the year, referral improves. A random
    # split hides this entirely.
    drift = (
        np.where(channel_idx == 0, -0.155 * month, 0.0)
        + np.where(channel_idx == 2, 0.135 * month, 0.0)
    )

    logit = (
        -3.55
        + engagement
        + size_effect
        + interaction
        + contact_effect
        + demo_effect
        + recency
        + channel_lift
        + plan_lift
        + drift
        + rng.normal(0, 0.35, n_samples)
    )
    y = rng.binomial(1, _sigmoid(logit)).astype(np.int8)

    # -- missing not at random --------------------------------------------
    # Self-serve signups skip the company-size field far more often, and that
    # silence carries information.
    missing_p = np.where(plan_idx == 1, 0.34, 0.07)
    company_size = company_size.astype(float)
    company_size[rng.random(n_samples) < missing_p] = np.nan

    numeric = np.column_stack(
        [
            company_size,
            days_since_signup,
            pages_viewed,
            sessions,
            email_opens,
            email_clicks,
            contact_attempts,
            demo_minutes,
            docs_read,
            seats_requested,
            rng.normal(0, 1, n_samples),
            rng.exponential(1, n_samples),
            rng.integers(0, 5, n_samples),
            rng.normal(50, 12, n_samples),
            rng.random(n_samples),
            rng.poisson(2, n_samples),
        ]
    ).astype(object)

    categorical = np.column_stack(
        [
            np.array(CHANNELS, dtype=object)[channel_idx],
            np.array(INDUSTRIES, dtype=object)[industry_idx],
            np.array(PLANS, dtype=object)[plan_idx],
            np.array(COUNTRIES, dtype=object)[country_idx],
        ]
    )

    return Dataset(
        X=np.hstack([numeric, categorical]),
        y=y,
        month=month,
        numeric_names=NUMERIC_FEATURES,
        categorical_names=CATEGORICAL_FEATURES,
    )


def time_split(data: Dataset, *, holdout_months: int = 3) -> tuple[Dataset, Dataset]:
    """Split by arrival month: earlier months train, later months test.

    The alternative - a random split - lets the model see leads from months it
    will be asked to predict, and quietly launders the drift baked into this
    dataset into an optimistic score. ``propensity compare-splits`` measures
    exactly how much that is worth.
    """
    if not 1 <= holdout_months < 12:
        raise ValueError(f"holdout_months must be in [1, 11], got {holdout_months}")

    cutoff = 12 - holdout_months
    train_mask = data.month < cutoff
    test_mask = ~train_mask

    def subset(mask: np.ndarray) -> Dataset:
        return Dataset(
            X=data.X[mask],
            y=data.y[mask],
            month=data.month[mask],
            numeric_names=data.numeric_names,
            categorical_names=data.categorical_names,
        )

    return subset(train_mask), subset(test_mask)
