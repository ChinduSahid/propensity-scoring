"""The CLI and the generated model card."""

from __future__ import annotations

import pytest

from propensity.cli import EXIT_ERROR, EXIT_OK, main

FAST = ["--rows", "3000"]


def test_train_reports_metrics_calibration_and_decision(capsys):
    assert main(["train", *FAST]) == EXIT_OK
    out = capsys.readouterr().out
    for section in ("Ranking quality", "PR-AUC", "Calibration", "Decision", "breakeven"):
        assert section in out


def test_compare_models(capsys):
    assert main(["compare-models", *FAST]) == EXIT_OK
    out = capsys.readouterr().out
    assert "logistic" in out and "gradient_boosting" in out


def test_compare_splits_holds_the_evaluation_set_fixed(capsys):
    assert main(["compare-splits", *FAST]) == EXIT_OK
    out = capsys.readouterr().out
    assert "both scored on the same" in out
    assert "earlier months only" in out


def test_sensitivity_shows_a_static_f1_threshold(capsys):
    assert main(["sensitivity", *FAST, "--costs", "60", "300"]) == EXIT_OK
    out = capsys.readouterr().out
    lines = [l for l in out.splitlines() if l.strip().startswith(("60", "300"))]
    assert len(lines) == 2
    f1_thresholds = {l.split()[2] for l in lines}
    assert len(f1_thresholds) == 1, "the F1 threshold must not move with the economics"


def test_card_is_written(tmp_path, capsys):
    out = tmp_path / "CARD.md"
    assert main(["card", *FAST, "-o", str(out)]) == EXIT_OK
    card = out.read_text(encoding="utf-8")
    for section in ("# Model card", "## Training data", "## Calibration", "## Decision rule", "## Limitations", "## Not licensed for"):
        assert section in card


def test_card_records_the_temporal_split(tmp_path):
    out = tmp_path / "CARD.md"
    main(["card", *FAST, "-o", str(out)])
    assert "Split by arrival month, not at random" in out.read_text(encoding="utf-8")


def test_impossible_economics_exit_two(capsys):
    assert main(["train", *FAST, "--value", "100", "--cost", "500"]) == EXIT_ERROR
    assert "worth contacting" in capsys.readouterr().err


def test_no_subcommand_is_rejected():
    with pytest.raises(SystemExit):
        main([])
