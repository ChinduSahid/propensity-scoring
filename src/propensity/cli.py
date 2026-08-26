"""Command line interface.

    propensity train                  # the whole story: metrics, calibration, decision
    propensity compare-models         # is the booster beating a linear baseline?
    propensity compare-splits         # what a random split would have told you
    propensity card -o MODEL_CARD.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .calibration import calibration_report
from .data import generate, time_split
from .decision import Economics, compare_policies, format_policies
from .evaluation import evaluate
from .model import train
from .report import model_card

EXIT_OK = 0
EXIT_ERROR = 2


def _rule(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def _economics(args: argparse.Namespace) -> Economics:
    return Economics(value_per_conversion=args.value, cost_per_contact=args.cost)


def _prepare(args: argparse.Namespace):
    data = generate(args.rows, seed=args.seed)
    return data, *time_split(data, holdout_months=args.holdout_months)


def cmd_train(args: argparse.Namespace) -> int:
    data, train_data, test_data = _prepare(args)
    economics = _economics(args)

    print(
        f"\n  {data.n_samples:,} leads, {data.base_rate:.1%} convert"
        f"   |   train {train_data.n_samples:,} (months 0-{11 - args.holdout_months})"
        f"   holdout {test_data.n_samples:,} (last {args.holdout_months})"
    )

    model = train(train_data, test_data, kind=args.model)
    metrics = evaluate(model.y_test, model.probabilities)

    _rule("Ranking quality")
    print(f"  PR-AUC              {metrics.pr_auc:.3f}   ({metrics.pr_auc_over_baseline:.2f}x the {metrics.base_rate:.3f} base rate)")
    print(f"  ROC-AUC             {metrics.roc_auc:.3f}   flattering at this imbalance")
    print(f"  Brier               {metrics.brier:.4f}")
    print(f"  Lift @ top 10%      {metrics.lift_at_10:.2f}x")
    print(f"  Recall @ top 10%    {metrics.recall_at_10:.3f}")

    calibration = calibration_report(model.y_test, model.probabilities)
    _rule("Calibration")
    print(f"  expected calibration error {calibration.expected_calibration_error:.4f}")
    print()
    print("  " + calibration.curve().replace("\n", "\n  "))

    policies = compare_policies(model.y_test, model.probabilities, economics)
    _rule("Decision")
    print(
        f"  conversion worth {economics.value_per_conversion:,.0f}, contact costs "
        f"{economics.cost_per_contact:,.0f}  ->  breakeven at "
        f"p > {economics.breakeven_probability:.4f}\n"
    )
    print("  " + format_policies(policies).replace("\n", "\n  "))
    return EXIT_OK


def cmd_compare_models(args: argparse.Namespace) -> int:
    _, train_data, test_data = _prepare(args)
    _rule("Model comparison on the holdout period")
    print(f"  {'model':<20} {'PR-AUC':>8} {'ROC-AUC':>9} {'Brier':>8} {'lift@10%':>9} {'ECE':>8}")
    print("  " + "-" * 66)
    scores = {}
    for kind in ("logistic", "gradient_boosting"):
        model = train(train_data, test_data, kind=kind)
        m = evaluate(model.y_test, model.probabilities)
        c = calibration_report(model.y_test, model.probabilities)
        scores[kind] = m
        print(
            f"  {kind:<20} {m.pr_auc:>8.3f} {m.roc_auc:>9.3f} {m.brier:>8.4f} "
            f"{m.lift_at_10:>9.2f} {c.expected_calibration_error:>8.4f}"
        )

    # Computed, never asserted. A hardcoded conclusion is a claim waiting to be
    # contradicted by the next parameter change.
    gap = scores["gradient_boosting"].pr_auc - scores["logistic"].pr_auc
    print("\n  A booster that cannot beat regularised logistic regression is not earning")
    print("  its complexity.")
    if gap > 0.005:
        print(f"  Here it earns it: {gap:+.3f} PR-AUC. The generating process contains an")
        print("  interaction between account size and engagement, and a contact-attempt")
        print("  effect that turns negative - neither is expressible in these features")
        print("  linearly.")
    else:
        print(f"  Here it does not: {gap:+.3f} PR-AUC. On this data the linear baseline is")
        print("  the model to ship.")
    return EXIT_OK


def cmd_compare_splits(args: argparse.Namespace) -> int:
    """Measure what training on the future is worth.

    The comparison has to hold the evaluation set fixed, or it is not measuring
    one thing. Both models are scored on exactly the same rows from the final
    months; the only difference is what they were allowed to learn from.

    - honest:  trained on earlier months only, as production would be
    - leaky:   trained on a same-sized random sample drawn from all months, so
               it has seen the *period* it is being scored on, though never
               these exact rows - which is precisely what a random split does

    Any gap is the value of having seen the future. In production you do not
    get to see the future, so a random split reports a number that cannot be
    reproduced once the model is live.
    """
    data = generate(args.rows, seed=args.seed)
    rng = np.random.default_rng(args.seed)

    cutoff = 12 - args.holdout_months
    late = np.flatnonzero(data.month >= cutoff)
    early = np.flatnonzero(data.month < cutoff)

    # Reserve half the late period as a fixed evaluation set neither model sees.
    shuffled_late = rng.permutation(late)
    eval_idx = shuffled_late[: len(shuffled_late) // 2]
    late_available = shuffled_late[len(shuffled_late) // 2 :]

    honest_idx = early
    pool = np.concatenate([early, late_available])
    leaky_idx = rng.choice(pool, size=len(honest_idx), replace=False)
    seen_late = int(np.isin(leaky_idx, late_available).sum())

    eval_data = _subset(data, eval_idx)
    honest = evaluate(*_scores(_subset(data, honest_idx), eval_data, args.model))
    leaky = evaluate(*_scores(_subset(data, leaky_idx), eval_data, args.model))

    _rule("Training on the past vs training on the future")
    print(f"  both scored on the same {len(eval_idx):,} held-out leads from the final {args.holdout_months} months")
    print(f"  leaky training set contains {seen_late:,} leads from that same period\n")
    print(f"  {'training set':<28} {'PR-AUC':>8} {'ROC-AUC':>9} {'lift@10%':>9}")
    print("  " + "-" * 56)
    print(f"  {'earlier months only':<28} {honest.pr_auc:>8.3f} {honest.roc_auc:>9.3f} {honest.lift_at_10:>9.2f}")
    print(f"  {'random sample of all months':<28} {leaky.pr_auc:>8.3f} {leaky.roc_auc:>9.3f} {leaky.lift_at_10:>9.2f}")

    gap = leaky.pr_auc - honest.pr_auc
    if gap > 0.005:
        verdict = (
            f"\n  Seeing the scoring period is worth {gap:+.3f} PR-AUC here. A random split"
            "\n  hands the model that advantage and then reports it as skill."
        )
    else:
        verdict = (
            f"\n  The gap is {gap:+.3f} PR-AUC - small on this dataset, because the drift is"
            "\n  in channel mix rather than in the behavioural features doing most of the"
            "\n  work. The temporal split is still the right default: it costs nothing and"
            "\n  the failure it guards against is silent when it does happen."
        )
    print(verdict)
    return EXIT_OK


def cmd_sensitivity(args: argparse.Namespace) -> int:
    """Sweep the contact cost and watch which thresholds move.

    This is the argument against optimising F1 in one table. F1 balances
    precision and recall, which is a claim about the economics - and it is the
    same claim no matter what the economics actually are. The threshold it
    picks does not move when the cost of a contact triples. The breakeven
    threshold does, because it is derived from the cost.
    """
    _, train_data, test_data = _prepare(args)
    model = train(train_data, test_data, kind=args.model)

    _rule("Threshold sensitivity to the cost of a contact")
    print(f"  conversion value fixed at {args.value:,.0f}\n")
    header = (
        f"  {'cost':>6} {'breakeven':>10} {'F1 thresh':>10} "
        f"{'F1 profit':>12} {'breakeven profit':>18} {'oracle':>11}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    for cost in args.costs:
        economics = Economics(value_per_conversion=args.value, cost_per_contact=cost)
        policies = {p.label.split(" (")[0]: p for p in compare_policies(model.y_test, model.probabilities, economics)}
        f1, breakeven, oracle = policies["F1-optimal"], policies["breakeven"], policies["best possible"]
        print(
            f"  {cost:>6,.0f} {economics.breakeven_probability:>10.3f} {f1.threshold:>10.3f} "
            f"{f1.profit:>12,.0f} {breakeven.profit:>18,.0f} {oracle.profit:>11,.0f}"
        )

    print(
        "\n  The F1 threshold is identical in every row. It cannot respond to the"
        "\n  economics because it never sees them, and at the higher contact costs"
        "\n  it loses money while the breakeven rule is still profitable."
    )
    return EXIT_OK


def _subset(data, idx):
    from .data import Dataset

    return Dataset(
        X=data.X[idx],
        y=data.y[idx],
        month=data.month[idx],
        numeric_names=data.numeric_names,
        categorical_names=data.categorical_names,
    )


def _scores(train_data, test_data, kind):
    model = train(train_data, test_data, kind=kind)
    return model.y_test, model.probabilities


def cmd_card(args: argparse.Namespace) -> int:
    _, train_data, test_data = _prepare(args)
    economics = _economics(args)

    model = train(train_data, test_data, kind=args.model)
    metrics = evaluate(model.y_test, model.probabilities)
    calibration = calibration_report(model.y_test, model.probabilities)
    policies = compare_policies(model.y_test, model.probabilities, economics)

    card = model_card(model, metrics, calibration, policies, economics, train_data, test_data)
    Path(args.output).write_text(card, encoding="utf-8")
    print(f"  wrote {args.output}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="propensity", description="Lead propensity modelling that ends in a decision.")
    sub = parser.add_subparsers(dest="command", required=True)

    def shared(p: argparse.ArgumentParser) -> None:
        p.add_argument("--rows", type=int, default=12_000, help="leads to generate (default: 12000)")
        p.add_argument("--seed", type=int, default=20260827)
        p.add_argument("--holdout-months", type=int, default=3, help="months held out (default: 3)")
        p.add_argument("--model", choices=("gradient_boosting", "logistic"), default="gradient_boosting")
        p.add_argument("--value", type=float, default=1200.0, help="value of a conversion (default: 1200)")
        p.add_argument("--cost", type=float, default=150.0, help="cost of a contact (default: 150)")

    train_cmd = sub.add_parser("train", help="train, evaluate, calibrate and decide")
    shared(train_cmd)
    train_cmd.set_defaults(func=cmd_train)

    models = sub.add_parser("compare-models", help="booster against a linear baseline")
    shared(models)
    models.set_defaults(func=cmd_compare_models)

    splits = sub.add_parser("compare-splits", help="temporal split against a random one")
    shared(splits)
    splits.set_defaults(func=cmd_compare_splits)

    sensitivity = sub.add_parser("sensitivity", help="how thresholds respond to the economics")
    shared(sensitivity)
    sensitivity.add_argument(
        "--costs",
        type=float,
        nargs="+",
        default=[60, 100, 150, 200, 250, 300],
        help="contact costs to sweep",
    )
    sensitivity.set_defaults(func=cmd_sensitivity)

    card = sub.add_parser("card", help="generate a model card")
    shared(card)
    card.add_argument("-o", "--output", default="MODEL_CARD.md")
    card.set_defaults(func=cmd_card)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as exc:
        print(f"propensity: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
