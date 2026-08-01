"""Turning the raw shot table into something a model can be scored on.

Two jobs, both of which are decisions rather than transcription, which is why they
live here and not in `ingest.py`:

  model_population()  which shots we are willing to be judged on
  split()             which seasons we are allowed to learn from

PR 3 builds `data/processed/shots.parquet` properly, with features and a documented
contract. Until then this module applies the same exclusions in memory so that the
PR 2 baseline is measured on exactly the population the PR 4 model will be measured
on. A baseline computed on a different set of shots is not a baseline, it is a
coincidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from gunner_xg import ingest

# The target. Understat records an own goal as its own `result` value rather than as
# a goal for the shooting player, so this comparison already treats them correctly -
# but we exclude them anyway, below, because they are not shot attempts.
GOAL_RESULT = "Goal"

# SPEC section 4. Both exclusions are judgment calls and both are reversible: delete
# a line here, rerun, get a different number. That is the test for whether something
# belongs in this layer rather than in `data/raw/`.
OWN_GOAL_RESULT = "OwnGoal"
PENALTY_SITUATION = "Penalty"

# SPEC PR 4. Train on the past, validate on the next season, test on everything
# after that. Stated as season *start* years: 2021 is the 2021/22 season.
TRAIN_LAST_SEASON = 2021
VALIDATION_SEASON = 2022
TEST_FIRST_SEASON = 2023


def add_target(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach `is_goal`, the thing every model in this repo is trying to predict."""
    frame = frame.copy()
    frame["is_goal"] = (frame["result"] == GOAL_RESULT).astype(int)
    return frame


def model_population(frame: pd.DataFrame) -> pd.DataFrame:
    """The shots we are prepared to be scored on.

    Two exclusions, for two different reasons:

    **Own goals** are recorded against the wrong team and are not attempts on goal
    in any sense a model could learn from. They are noise with a location attached.

    **Penalties** convert at 80% from a fixed spot, regardless of anything in our
    feature set. Left in, they would be the highest-xG shots in the data by a
    distance, and a model would spend its capacity learning "the penalty spot is
    good" - which we already knew - while telling us nothing about open play. They
    are better handled as a constant, and the README says so.
    """
    keep = (frame["result"] != OWN_GOAL_RESULT) & (
        frame["situation"] != PENALTY_SITUATION
    )
    return frame.loc[keep].reset_index(drop=True)


def load(path: str | None = None) -> pd.DataFrame:
    """The raw shot table, with the target attached and the exclusions applied."""
    return model_population(add_target(ingest.load_raw_shots(path)))


@dataclass(frozen=True)
class Split:
    """A chronological train/validation split.

    Note what is *not* an attribute here. The test set exists, and `open_test_set()`
    below will hand it to you, but it is deliberately not reachable from the object
    you get while you are still making decisions. SPEC rule 3 says the test set is
    touched once; putting it one import away from every experiment is how that rule
    quietly stops being true.
    """

    train: pd.DataFrame
    validation: pd.DataFrame

    def __repr__(self) -> str:
        return (
            f"Split(train={len(self.train):,} shots "
            f"<={TRAIN_LAST_SEASON}/{TRAIN_LAST_SEASON % 100 + 1}, "
            f"validation={len(self.validation):,} shots "
            f"{VALIDATION_SEASON}/{VALIDATION_SEASON % 100 + 1})"
        )


def split(frame: pd.DataFrame) -> Split:
    """Cut the shots by season: train on the past, validate on the next season.

    **Never shuffle this.** A random split would put a shot from May 2024 in the
    training set and a shot from August 2023 in the validation set, and the model
    would be learning from the future to predict the past. It scores better that
    way - which is exactly the problem, because you cannot do it in production and
    the flattering number is the one you would have reported.

    Here the leak would be mild, because a shot does not tell you much about the
    shot after it. It is far from mild once features involve a player's form, a
    team's season, or anything else aggregated over time. The habit is what matters.
    """
    train = frame.loc[frame["season"] <= TRAIN_LAST_SEASON]
    validation = frame.loc[frame["season"] == VALIDATION_SEASON]
    return Split(
        train=train.reset_index(drop=True),
        validation=validation.reset_index(drop=True),
    )


def explorable(frame: pd.DataFrame) -> pd.DataFrame:
    """Every season we are allowed to look at: 2014/15 through 2022/23.

    EDA is not innocent. The conversion tables in `eda.py` are the evidence PR 3
    uses to decide which features to build - so computing them over the test
    seasons would mean the feature set was chosen, in part, by looking at the data
    the model is supposed to be judged on. That is the leak in rule 3, just
    arriving through the side door rather than through a call to `.score()`.

    So the relationship tables run on this. Counting rows and describing the
    dataset - "116,448 shots, 444 own goals" - is fine on everything, because a row
    count cannot tell you which feature to engineer.
    """
    return frame.loc[frame["season"] < TEST_FIRST_SEASON].reset_index(drop=True)


def open_test_set(frame: pd.DataFrame) -> pd.DataFrame:
    """The held-out seasons, 2023/24 onward. Opening this spends something.

    SPEC rule 3: every decision made after looking at the test set has to be
    written down as a caveat, because the test set's only value is that nothing
    about the model was chosen in response to it. Look at it twice and the second
    number is just a validation score wearing a better name.

    Nothing in PR 2 calls this - the baseline is reported on validation only, and
    `tests/test_baseline.py` enforces that. It is scheduled to be opened once, in
    PR 5, scoring the baseline, the model and Understat's own xG in a single pass.
    """
    return frame.loc[frame["season"] >= TEST_FIRST_SEASON].reset_index(drop=True)
