"""Tests for log loss and Brier score.

Two kinds of test here, doing different jobs. Most check our loops against numbers
worked out by hand, so a reader can verify the implementation without trusting a
library. A few check us against scikit-learn, so that when PR 4 stops hand-rolling
and starts importing, the numbers do not silently move.

Then there is `test_accuracy_would_reward_a_useless_model`, which is not really a
test of the code. It is SPEC rule 5, executable.
"""

from __future__ import annotations

import math

import pytest
from sklearn.metrics import brier_score_loss
from sklearn.metrics import log_loss as sklearn_log_loss

from gunner_xg import metrics


def test_log_loss_of_a_coin_flip_is_log_two() -> None:
    """Predict 0.5 for everything and you are charged -log(0.5) per shot, whatever
    happens. It is the score of having no opinion."""
    assert metrics.log_loss([1, 0, 1, 0], [0.5] * 4) == pytest.approx(math.log(2))


def test_log_loss_charges_you_for_the_outcome_that_happened() -> None:
    """One goal predicted at 0.8, one miss predicted at 0.1.

    The goal costs -log(0.8); the miss costs -log(1 - 0.1), because the probability
    we gave to "no goal" was 0.9.
    """
    expected = (-math.log(0.8) + -math.log(0.9)) / 2
    assert metrics.log_loss([1, 0], [0.8, 0.1]) == pytest.approx(expected)


def test_a_perfect_prediction_scores_almost_zero() -> None:
    assert metrics.log_loss([1, 0], [1.0, 0.0]) == pytest.approx(0.0, abs=1e-12)
    assert metrics.brier_score([1, 0], [1.0, 0.0]) == 0.0


def test_confidently_wrong_is_expensive_but_survivable() -> None:
    """Without the epsilon clamp this would be infinity and would poison the mean.

    It should still hurt a lot: being sure a shot would not score when it did costs
    ~34.5, against 0.69 for having said 0.5. That asymmetry is the whole character
    of log loss - it is a metric about humility.
    """
    disaster = metrics.log_loss([1], [0.0])
    assert math.isfinite(disaster)
    assert disaster > 30
    assert metrics.log_loss([1], [0.5]) < 1


def test_brier_score_is_mean_squared_error() -> None:
    expected = ((0.8 - 1) ** 2 + (0.1 - 0) ** 2) / 2
    assert metrics.brier_score([1, 0], [0.8, 0.1]) == pytest.approx(expected)


def test_brier_score_of_no_opinion_is_a_quarter() -> None:
    assert metrics.brier_score([1, 0, 1, 0], [0.5] * 4) == pytest.approx(0.25)


def test_brier_score_is_bounded_where_log_loss_is_not() -> None:
    """The reason to report both: the worst Brier score is 1.0, always."""
    assert metrics.brier_score([1], [0.0]) == 1.0


def test_our_loops_agree_with_scikit_learn() -> None:
    """PR 4 onward will use the library. The numbers must not move when it does."""
    y_true = [1, 0, 0, 1, 0, 0, 0, 1, 0, 0]
    y_pred = [0.9, 0.05, 0.3, 0.44, 0.12, 0.01, 0.6, 0.77, 0.2, 0.33]

    assert metrics.log_loss(y_true, y_pred) == pytest.approx(
        sklearn_log_loss(y_true, y_pred), abs=1e-12
    )
    assert metrics.brier_score(y_true, y_pred) == pytest.approx(
        brier_score_loss(y_true, y_pred), abs=1e-12
    )


def test_base_rate_counts_goals_over_shots() -> None:
    assert metrics.base_rate([1, 0, 0, 0, 0, 0, 0, 0, 0, 0]) == pytest.approx(0.1)


def test_the_base_rate_is_the_best_constant_prediction() -> None:
    """Why the PR 2 baseline is an honest floor rather than a strawman.

    No other fixed number beats the observed rate on either metric, so a model that
    fails to beat it has not merely lost to a weak opponent - it has failed to find
    any signal a constant does not already have.
    """
    shots = [1] * 10 + [0] * 90
    rate = metrics.base_rate(shots)

    best_log_loss = metrics.log_loss(shots, [rate] * 100)
    best_brier = metrics.brier_score(shots, [rate] * 100)

    for other in (0.02, 0.05, 0.08, 0.12, 0.2, 0.5):
        assert metrics.log_loss(shots, [other] * 100) > best_log_loss
        assert metrics.brier_score(shots, [other] * 100) > best_brier


def test_accuracy_would_reward_a_useless_model() -> None:
    """SPEC rule 5, made concrete.

    A hundred shots, ten of them goals. The "model" says every shot is a miss. It
    has no idea what a shot even is, and it is right 90% of the time - which a
    genuinely good xG model barely improves on, because a good xG model says 0.4 for
    a good chance and 0.4 rounds down to "miss" too.

    Both proper scoring rules see through it immediately: predicting a flat 0.0 is
    catastrophic, and even predicting the base rate - which is the least informed
    honest answer available - scores better than the confident lie.
    """
    shots = [1] * 10 + [0] * 90

    never_a_goal = [0.0] * 100
    correct_calls = sum(1 for actual in shots if actual == 0)
    assert correct_calls / len(shots) == 0.9

    honest_but_ignorant = [0.1] * 100
    assert metrics.log_loss(shots, honest_but_ignorant) < metrics.log_loss(
        shots, never_a_goal
    )
    assert metrics.brier_score(shots, honest_but_ignorant) < metrics.brier_score(
        shots, never_a_goal
    )


def test_calling_accuracy_fails_loudly() -> None:
    with pytest.raises(NotImplementedError, match="SPEC rule 5"):
        metrics.accuracy([1, 0], [0.5, 0.5])


def test_mismatched_lengths_are_caught() -> None:
    """`zip` without `strict=True` would silently score only the first two shots."""
    with pytest.raises(ValueError):
        metrics.log_loss([1, 0, 1], [0.5, 0.5])


def test_predictions_outside_zero_to_one_are_rejected() -> None:
    """A model that emits a log-odds instead of a probability is a real bug, and it
    should fail here rather than produce a plausible-looking score."""
    with pytest.raises(ValueError, match="probabilities"):
        metrics.log_loss([1, 0], [1.4, 0.2])


def test_scoring_nothing_is_an_error_not_a_zero() -> None:
    """An empty validation set means a broken split, and a score of 0.0 would look
    like a perfect model."""
    with pytest.raises(ValueError, match="empty"):
        metrics.brier_score([], [])


def test_summarise_reports_the_context_alongside_the_scores() -> None:
    summary = metrics.summarise([1, 0, 0, 0], [0.25] * 4)
    assert summary["n_shots"] == 4
    assert summary["goals"] == 1
    assert summary["observed_rate"] == pytest.approx(0.25)
    assert summary["brier_score"] == pytest.approx(0.1875)
