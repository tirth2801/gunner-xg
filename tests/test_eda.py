"""Tests for the conversion-rate tables.

These numbers go into a lesson, which under SPEC rule 6 means they have to be
reproducible by running code in this repo rather than remembered from a notebook
session. So the aggregation is tested like anything else.
"""

from __future__ import annotations

import pandas as pd
import pytest

from gunner_xg import dataset, eda


@pytest.fixture
def frame() -> pd.DataFrame:
    """Twenty shots: ten headers converting at 30%, ten footed converting at 10%."""
    rows = [
        {
            "body_part": "Head",
            "result": "Goal" if i < 3 else "MissedShots",
            "season": 2014,
        }
        for i in range(10)
    ] + [
        {
            "body_part": "RightFoot",
            "result": "Goal" if i < 1 else "MissedShots",
            "season": 2015,
        }
        for i in range(10)
    ]
    return dataset.add_target(pd.DataFrame(rows))


def test_overview_counts_shots_and_goals(frame: pd.DataFrame) -> None:
    summary = eda.overview(frame)
    assert summary["shots"] == 20
    assert summary["goals"] == 4
    assert summary["conversion_rate"] == pytest.approx(0.2)
    assert summary["first_season"] == 2014
    assert summary["last_season"] == 2015


def test_conversion_by_column_divides_goals_by_shots(frame: pd.DataFrame) -> None:
    table = eda.conversion_by(frame, "body_part")
    assert table.loc["Head", "conversion_rate"] == pytest.approx(0.3)
    assert table.loc["RightFoot", "conversion_rate"] == pytest.approx(0.1)


def test_the_vs_overall_column_shows_the_lift(frame: pd.DataFrame) -> None:
    """The column that answers 'is this worth making a feature?' - a slice that
    barely moves off the overall rate is not carrying much."""
    table = eda.conversion_by(frame, "body_part")
    assert table.loc["Head", "vs_overall"] == pytest.approx(0.1)
    assert table.loc["RightFoot", "vs_overall"] == pytest.approx(-0.1)


def test_sorting_by_shots_puts_the_big_samples_first() -> None:
    """A 50% conversion rate off four shots is noise, and it should not lead the
    table as though it were a finding."""
    rows = [{"body_part": "Head", "result": "Goal", "season": 2014}] * 2
    rows += [{"body_part": "Head", "result": "MissedShots", "season": 2014}] * 2
    rows += [{"body_part": "RightFoot", "result": "MissedShots", "season": 2014}] * 96
    table = eda.conversion_by(dataset.add_target(pd.DataFrame(rows)), "body_part")

    assert list(table.index) == ["RightFoot", "Head"]
    assert list(
        eda.conversion_by(
            dataset.add_target(pd.DataFrame(rows)), "body_part", sort="rate"
        ).index
    ) == ["Head", "RightFoot"]


def test_sorting_by_key_keeps_seasons_in_order(frame: pd.DataFrame) -> None:
    table = eda.conversion_by(frame, "season", sort="key")
    assert list(table.index) == [2014, 2015]


def test_format_table_renders_counts_and_rates(frame: pd.DataFrame) -> None:
    text = eda.format_table(eda.conversion_by(frame, "body_part"), "body_part")
    assert "Head" in text
    assert "30.00%" in text
