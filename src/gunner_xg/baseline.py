"""The dumbest model that could work, and the bar every later model must clear.

The model is one number. Take the proportion of training shots that were goals, and
predict that same value for every shot forever - a tap-in and a shot from the
halfway line get identical predictions, because this model does not look at the
shot at all.

That is the point. SPEC rule 1: a baseline before a model. Once this number exists,
"my logistic regression scores 0.29" stops being a fact about nothing and becomes
"my logistic regression is worth 0.04 of log loss over knowing literally nothing
about the shot." If a model cannot beat a constant, it has not learned anything -
and models fail to beat this more often than anyone likes to admit.

It is also the honest floor rather than a strawman. The base rate is genuinely the
best possible *constant* prediction: any other fixed number scores worse on both
metrics. Beating it requires the model to have found real signal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from gunner_xg import dataset, metrics


@dataclass(frozen=True)
class BaseRateBaseline:
    """Predicts the training-set conversion rate for every shot, always."""

    rate: float
    n_train: int

    @classmethod
    def fit(cls, y_train: pd.Series) -> BaseRateBaseline:
        """'Training' is one division. That is the entire model.

        Note that it is fitted on the *training* seasons only, never on everything.
        For a constant this barely matters - fitting on all twelve seasons moves the
        validation log loss by 0.00006 - and that is precisely why it is worth being
        strict about now. The leak is invisible at this scale, so the only thing
        that will stop you leaking later, when it is worth 0.05 and a wrong
        conclusion, is the habit of not doing it.
        """
        return cls(rate=metrics.base_rate(y_train), n_train=len(y_train))

    def predict(self, shots: pd.DataFrame) -> list[float]:
        """The same number, once per shot. It never reads a single column."""
        return [self.rate] * len(shots)

    def score(self, shots: pd.DataFrame) -> dict[str, float]:
        return metrics.summarise(shots["is_goal"].tolist(), self.predict(shots))


def evaluate(frame: pd.DataFrame | None = None) -> dict[str, Any]:
    """Fit the baseline on the training seasons and score it on validation.

    The test set is not touched here, and `dataset.Split` does not carry it - see
    SPEC rule 3 and `dataset.open_test_set`. The number this returns for
    `validation` is the bar quoted in `docs/lessons/02-*.md` and the README.
    """
    frame = dataset.load() if frame is None else frame
    parts = dataset.split(frame)
    model = BaseRateBaseline.fit(parts.train["is_goal"])

    return {
        "base_rate": model.rate,
        "train": model.score(parts.train),
        "validation": model.score(parts.validation),
    }


def format_report(report: dict[str, Any]) -> str:
    """The baseline as text, for `gunner-xg baseline` and for pasting into a lesson."""
    lines = [
        "Baseline: predict the training conversion rate for every shot",
        f"  rate fitted on seasons <= {dataset.TRAIN_LAST_SEASON}/"
        f"{dataset.TRAIN_LAST_SEASON % 100 + 1}: {report['base_rate']:.5f} "
        f"({report['base_rate'] * 100:.3f}%)",
        "",
        f"{'':<12}{'shots':>9}{'goals':>8}{'observed':>10}{'log loss':>11}{'brier':>10}",
    ]
    for name in ("train", "validation"):
        scores = report[name]
        lines.append(
            f"{name:<12}{scores['n_shots']:>9,}{scores['goals']:>8,}"
            f"{scores['observed_rate'] * 100:>9.2f}%"
            f"{scores['log_loss']:>11.5f}{scores['brier_score']:>10.5f}"
        )
    lines += [
        "",
        "The validation log loss is the bar. Every later model reports against it.",
        "The test seasons are sealed until PR 5 (SPEC rule 3).",
    ]
    return "\n".join(lines)
