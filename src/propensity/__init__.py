"""propensity-scoring - lead scoring that ends in a decision, not a score.

    from propensity import generate, time_split, train, evaluate, Economics
    from propensity import compare_policies

    data = generate(12_000)
    train_data, test_data = time_split(data)
    model = train(train_data, test_data)

    print(evaluate(model.y_test, model.probabilities).pr_auc)
    print(compare_policies(model.y_test, model.probabilities,
                           Economics(value_per_conversion=1200, cost_per_contact=40)))
"""

from .calibration import (
    CalibrationBin,
    CalibrationReport,
    calibrate,
    calibration_report,
)
from .data import Dataset, generate, time_split
from .decision import (
    Decision,
    Economics,
    compare_policies,
    evaluate_threshold,
    f1_optimal_threshold,
    format_policies,
    optimal_threshold,
    sweep,
)
from .evaluation import RankingMetrics, evaluate, gains_table, lift_at_k, recall_at_k
from .model import TrainedModel, build_model, build_preprocessor, train
from .report import model_card

__version__ = "0.1.0"

__all__ = [
    "CalibrationBin",
    "CalibrationReport",
    "Dataset",
    "Decision",
    "Economics",
    "RankingMetrics",
    "TrainedModel",
    "build_model",
    "build_preprocessor",
    "calibrate",
    "calibration_report",
    "compare_policies",
    "evaluate",
    "evaluate_threshold",
    "f1_optimal_threshold",
    "format_policies",
    "gains_table",
    "generate",
    "lift_at_k",
    "model_card",
    "optimal_threshold",
    "recall_at_k",
    "sweep",
    "time_split",
    "train",
    "__version__",
]
