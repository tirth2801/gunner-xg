"""Scoring a probability, written out the long way.

An xG model does not answer "goal or not". It answers "how likely was that to be a
goal", and the output is a number between 0 and 1. That makes most of the metrics
you have met useless here, because they all want a yes/no answer first.

The two we use are **proper scoring rules**: they are minimised when you report the
probability you actually believe. That property is the whole reason they are the
right tools. A metric without it can be gamed - you can improve your score by
reporting something other than your honest belief - and a model tuned against a
gameable metric learns to game it.

**Log loss** asks *how surprised were you by what happened?* If a shot goes in and
you said 0.02, `-log(0.02)` is 3.9 - a large penalty. If you said 0.9, it is 0.1.
The logarithm means confident-and-wrong is punished brutally: predicting 0.001 for
a shot that scores costs 6.9, more than seventy times the cost of having said 0.5
and shrugged. It is the metric that cares about the tails.

**Brier score** is just mean squared error on probabilities: `(predicted -
actual)^2`. It punishes the same mistakes more gently - the worst possible single
error costs 1.0, where log loss would charge you infinity. It is easier to explain
to someone who does not want a lecture, and it is bounded, which makes it a useful
sanity check when a log loss looks implausible.

Report both. They usually agree; when they disagree it is because a handful of
confident wrong predictions are dominating the log loss, and that is worth knowing.

**There is deliberately no `accuracy` in this module.** SPEC rule 5 bans it, and the
reason is in the data: about 10% of shots are goals, so a model that answers "no" to
every shot is right 90% of the time. A serious xG model barely improves on that
accuracy, yet the "no" model is worth exactly nothing, because it cannot tell a tap-in
from a shot from the halfway line. See `tests/test_metrics.py` for that demonstration made
concrete.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

# log(0) is negative infinity, so a model that says 0.0 for a shot that goes in
# scores an infinite loss and takes the whole average with it. Every library does
# the same thing: nudge predictions away from the endpoints before taking the log.
# The value is scikit-learn's, so our numbers and theirs agree exactly.
EPSILON = 1e-15


def _paired(y_true: Iterable[object], y_pred: Iterable[float]) -> list[tuple[int, float]]:
    """Line up outcomes with predictions, as plain Python ints and floats.

    Everything upstream is a pandas Series of nullable dtypes, and a `pd.NA` that
    silently propagates through an average is a genuinely nasty bug to find. So we
    convert once, here, and let a bad value blow up loudly at the boundary instead.
    """
    pairs = [
        (int(actual), float(predicted))
        for actual, predicted in zip(y_true, y_pred, strict=True)
    ]
    if not pairs:
        raise ValueError("cannot score an empty set of shots")
    for actual, predicted in pairs:
        if actual not in (0, 1):
            raise ValueError(f"outcomes must be 0 or 1, got {actual!r}")
        if not 0.0 <= predicted <= 1.0:
            raise ValueError(f"predictions must be probabilities, got {predicted!r}")
    return pairs


def log_loss(
    y_true: Iterable[object], y_pred: Iterable[float], epsilon: float = EPSILON
) -> float:
    """Mean negative log likelihood. Lower is better; 0 is perfect.

    Written as an explicit `if` rather than the usual one-line algebra

        -(y * log(p) + (1 - y) * log(1 - p))

    because that form is only compact by virtue of one of its two terms always
    being multiplied by zero. The branch below says the same thing out loud: score
    the probability you gave to the thing that actually happened.
    """
    total = 0.0
    pairs = _paired(y_true, y_pred)

    for actual, predicted in pairs:
        # Clamp away from 0 and 1 so an over-confident prediction is expensive
        # rather than fatal.
        probability = min(max(predicted, epsilon), 1.0 - epsilon)

        if actual == 1:
            # It was a goal. We are charged for the probability we gave the goal.
            total += -math.log(probability)
        else:
            # It was not. We are charged for the probability we gave "no goal",
            # which is whatever is left over.
            total += -math.log(1.0 - probability)

    return total / len(pairs)


def brier_score(y_true: Iterable[object], y_pred: Iterable[float]) -> float:
    """Mean squared error between the predicted probability and the outcome.

    Lower is better. 0 is perfect, 0.25 is what you get by saying 0.5 to
    everything, and 1.0 is the worst single prediction possible.
    """
    total = 0.0
    pairs = _paired(y_true, y_pred)

    for actual, predicted in pairs:
        total += (predicted - actual) ** 2

    return total / len(pairs)


def base_rate(y_true: Iterable[object]) -> float:
    """The proportion of these shots that were goals.

    Counted with a loop rather than `.mean()` because this single number is the
    entire PR 2 baseline, and it should be obvious that nothing clever happens to
    it on the way out.
    """
    goals = 0
    total = 0
    for actual in y_true:
        goals += int(actual)
        total += 1
    if total == 0:
        raise ValueError("cannot take a base rate of no shots")
    return goals / total


def accuracy(y_true: Iterable[object], y_pred: Iterable[float]) -> float:
    """Banned by SPEC rule 5. Exists only so the lesson can show why.

    Kept here, loudly, rather than left out: the argument against accuracy is more
    convincing when you can run it. Never call this to evaluate a model.
    """
    raise NotImplementedError(
        "accuracy is banned - see SPEC rule 5. ~10% of shots are goals, so "
        "'never a goal' scores ~90% while being useless. Use log_loss or "
        "brier_score. The demonstration lives in tests/test_metrics.py."
    )


def summarise(y_true: Sequence[object], y_pred: Sequence[float]) -> dict[str, float]:
    """Both metrics plus the context needed to read them, as one dict."""
    return {
        "n_shots": len(y_true),
        "goals": sum(int(actual) for actual in y_true),
        "observed_rate": base_rate(y_true),
        "log_loss": log_loss(y_true, y_pred),
        "brier_score": brier_score(y_true, y_pred),
    }
