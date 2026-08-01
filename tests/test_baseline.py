"""Tests for the base-rate baseline.

The model is one number, so most of these are less about arithmetic than about the
properties that make it a legitimate bar: it ignores the shot, it is fitted on the
past only, and it never reads the test seasons.
"""

from __future__ import annotations

import pandas as pd
import pytest

from gunner_xg import baseline, dataset, metrics


@pytest.fixture
def seasons() -> pd.DataFrame:
    """1,000 shots per season, 2014/15 to 2025/26, with a deliberately different
    conversion rate in each block so a leak would be visible in the fitted rate."""
    rows = []
    for season in range(2014, 2026):
        goals = 100 if season <= dataset.TRAIN_LAST_SEASON else 250
        for shot in range(1000):
            rows.append(
                {
                    "season": season,
                    "result": "Goal" if shot < goals else "MissedShots",
                    "situation": "OpenPlay",
                }
            )
    return dataset.add_target(pd.DataFrame(rows))


def test_fit_is_just_the_conversion_rate() -> None:
    model = baseline.BaseRateBaseline.fit(pd.Series([1, 0, 0, 0, 0, 0, 0, 0, 0, 0]))
    assert model.rate == pytest.approx(0.1)
    assert model.n_train == 10


def test_the_prediction_ignores_the_shot(seasons: pd.DataFrame) -> None:
    """A tap-in and a shot from the halfway line get the same number. That is what
    makes it a floor: any signal at all should beat it."""
    model = baseline.BaseRateBaseline.fit(seasons["is_goal"])
    predictions = model.predict(seasons)

    assert len(predictions) == len(seasons)
    assert len(set(predictions)) == 1


def test_it_learns_only_from_the_training_seasons(seasons: pd.DataFrame) -> None:
    """The later seasons convert at 25% here. If the fitted rate drifts above 10%,
    something has leaked the future into the fit."""
    report = baseline.evaluate(seasons)
    assert report["base_rate"] == pytest.approx(0.10)


def test_evaluate_never_reads_the_test_seasons(seasons: pd.DataFrame) -> None:
    """SPEC rule 3. Eight training seasons and one validation season are in scope;
    the three test seasons - 3,000 shots - must be untouched."""
    report = baseline.evaluate(seasons)

    assert report["train"]["n_shots"] == 8 * 1000
    assert report["validation"]["n_shots"] == 1000
    assert "test" not in report


def test_scoring_a_shifted_validation_season_costs_something(
    seasons: pd.DataFrame,
) -> None:
    """The validation season converts at 25% while the model predicts 10%.

    This is the chronological split doing its job: it makes drift *visible* as a
    worse score, where a random shuffle would have averaged the drift away and
    reported a number the model could not reproduce in a real season.
    """
    report = baseline.evaluate(seasons)
    assert report["validation"]["log_loss"] > report["train"]["log_loss"]
    assert report["validation"]["observed_rate"] == pytest.approx(0.25)


def test_no_other_constant_beats_it_on_its_own_training_data(
    seasons: pd.DataFrame,
) -> None:
    """The claim that makes this an honest baseline rather than a strawman."""
    parts = dataset.split(seasons)
    model = baseline.BaseRateBaseline.fit(parts.train["is_goal"])
    truth = parts.train["is_goal"].tolist()

    best = metrics.log_loss(truth, model.predict(parts.train))
    for other in (0.01, 0.05, 0.09, 0.11, 0.3, 0.9):
        assert metrics.log_loss(truth, [other] * len(truth)) > best


def test_the_report_renders_without_the_data_directory(seasons: pd.DataFrame) -> None:
    text = baseline.format_report(baseline.evaluate(seasons))
    assert "log loss" in text
    assert "validation" in text
    assert "sealed until PR 5" in text
