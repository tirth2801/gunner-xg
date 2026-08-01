"""Tests for the population filter and the chronological split.

Both are the enforcement points for SPEC rules 2 and 3, so these tests are less
about "does the code work" and more about "is the rule still true".
"""

from __future__ import annotations

import pandas as pd
import pytest

from gunner_xg import dataset


def shots(seasons: list[int], results: list[str], situations: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"season": seasons, "result": results, "situation": situations})


@pytest.fixture
def mixed() -> pd.DataFrame:
    """One shot per season from 2014/15 to 2025/26, with the awkward cases seeded in."""
    seasons = list(range(2014, 2026))
    results = ["Goal"] * 12
    situations = ["OpenPlay"] * 12
    results[3] = "OwnGoal"  # 2017/18, in the training range
    situations[9] = "Penalty"  # 2023/24, in the test range
    results[6] = "SavedShot"  # 2020/21
    return shots(seasons, results, situations)


def test_target_is_true_only_for_goals(mixed: pd.DataFrame) -> None:
    frame = dataset.add_target(mixed)
    assert frame["is_goal"].sum() == 10
    assert frame.loc[frame["result"] == "SavedShot", "is_goal"].eq(0).all()


def test_own_goals_are_not_counted_as_goals(mixed: pd.DataFrame) -> None:
    """Understat gives own goals their own `result`, so the target is already right.

    Worth pinning: if this ever changed upstream, own goals would start scoring for
    the team that conceded them and every conversion rate in the repo would drift.
    """
    frame = dataset.add_target(mixed)
    assert frame.loc[frame["result"] == "OwnGoal", "is_goal"].eq(0).all()


def test_population_drops_own_goals_and_penalties(mixed: pd.DataFrame) -> None:
    frame = dataset.model_population(dataset.add_target(mixed))
    assert len(frame) == 10
    assert "OwnGoal" not in set(frame["result"])
    assert "Penalty" not in set(frame["situation"])


def test_the_exclusions_do_not_touch_the_raw_layer(mixed: pd.DataFrame) -> None:
    """Lesson 01's rule: `data/raw/` records what Understat said. These filters are
    reversible decisions and must stay in memory until PR 3 writes them down."""
    dataset.model_population(dataset.add_target(mixed))
    assert "OwnGoal" in set(mixed["result"])
    assert "Penalty" in set(mixed["situation"])


def test_split_is_chronological(mixed: pd.DataFrame) -> None:
    parts = dataset.split(dataset.add_target(mixed))
    assert parts.train["season"].max() <= dataset.TRAIN_LAST_SEASON
    assert set(parts.validation["season"]) == {dataset.VALIDATION_SEASON}
    assert parts.train["season"].max() < parts.validation["season"].min()


def test_no_shot_appears_in_both_halves(mixed: pd.DataFrame) -> None:
    parts = dataset.split(dataset.add_target(mixed))
    assert set(parts.train["season"]) & set(parts.validation["season"]) == set()


def test_the_split_never_hands_over_the_test_seasons(mixed: pd.DataFrame) -> None:
    """SPEC rule 3, enforced structurally rather than by good intentions.

    `Split` has no `test` attribute, so no experiment can reach the held-out seasons
    by accident - it has to call `open_test_set` and mean it.
    """
    parts = dataset.split(dataset.add_target(mixed))
    assert not hasattr(parts, "test")
    for part in (parts.train, parts.validation):
        assert (part["season"] < dataset.TEST_FIRST_SEASON).all()


def test_exploration_stops_at_the_validation_season(mixed: pd.DataFrame) -> None:
    """EDA is not innocent - its tables are the evidence PR 3 picks features from.

    Measuring relationships over the test seasons would let the held-out data choose
    the feature set, which is rule 3 leaking in through the side door rather than
    through a call to `.score()`.
    """
    visible = dataset.explorable(dataset.add_target(mixed))
    assert (visible["season"] <= dataset.VALIDATION_SEASON).all()
    assert len(visible) == 9


def test_counting_rows_is_still_allowed_on_everything(mixed: pd.DataFrame) -> None:
    """The line we drew: describe the dataset on all of it, measure on the visible
    part. A row count cannot tell you which feature to engineer."""
    frame = dataset.add_target(mixed)
    assert len(frame) == 12
    assert len(dataset.explorable(frame)) < len(frame)


def test_opening_the_test_set_gives_the_held_out_seasons(mixed: pd.DataFrame) -> None:
    held_out = dataset.open_test_set(dataset.add_target(mixed))
    assert (held_out["season"] >= dataset.TEST_FIRST_SEASON).all()
    assert set(held_out["season"]) == {2023, 2024, 2025}


def test_split_boundaries_match_the_spec() -> None:
    """PR 4 states them in prose; this is the copy that has to stay true."""
    assert dataset.TRAIN_LAST_SEASON == 2021
    assert dataset.VALIDATION_SEASON == 2022
    assert dataset.TEST_FIRST_SEASON == 2023
    assert dataset.VALIDATION_SEASON == dataset.TRAIN_LAST_SEASON + 1
    assert dataset.TEST_FIRST_SEASON == dataset.VALIDATION_SEASON + 1
