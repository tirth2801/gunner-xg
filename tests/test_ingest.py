"""Tests for the raw-layer parser.

All offline: they run against a committed fixture that is a trimmed copy of a real
Understat match page, so they work on a fresh clone with no `data/` directory.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from gunner_xg import config, ingest

FIXTURE = Path(__file__).parent / "fixtures" / "match_9999.json"


@pytest.fixture
def payload() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture
def shots(payload: dict) -> pd.DataFrame:
    return ingest.to_frame(ingest.parse_match(payload))


def test_parses_every_shot_from_both_sides(shots: pd.DataFrame) -> None:
    assert len(shots) == 5
    assert set(shots["team"]) == {"Arsenal", "Crystal Palace"}
    assert shots["is_home"].sum() == 3


def test_columns_match_the_declared_schema(shots: pd.DataFrame) -> None:
    assert list(shots.columns) == list(ingest.RAW_SHOT_SCHEMA)


def test_source_xg_is_renamed_at_the_boundary(shots: pd.DataFrame) -> None:
    """SPEC rule 4. Understat's own model must never look like one of our columns.

    If this fails, some downstream feature selection could sweep up the answer and
    the model would score beautifully while having learned nothing.
    """
    assert "xg" not in {column.lower() for column in shots.columns} - {"understat_xg"}
    assert "understat_xg" in shots.columns
    assert shots["understat_xg"].max() == pytest.approx(0.9127572, abs=1e-6)


def test_last_action_survives_ingestion(shots: pd.DataFrame) -> None:
    """The whole reason we parse the JSON ourselves - soccerdata drops this field."""
    assert set(shots["last_action"]) == {"Pass", "Cross", "Standard", "None"}


def test_strings_are_converted_to_numbers(shots: pd.DataFrame) -> None:
    assert shots["location_x"].between(0, 1).all()
    assert shots["location_y"].between(0, 1).all()
    assert shots["minute"].dtype == "Int64"
    assert shots["date"].dtype == "datetime64[ns]"


def test_missing_assist_becomes_null_not_empty_string(shots: pd.DataFrame) -> None:
    ramsey = shots.loc[shots["player"] == "Aaron Ramsey"].iloc[0]
    assert pd.isna(ramsey["assist_player"])

    wilshere = shots.loc[shots["player"] == "Jack Wilshere"].iloc[0]
    assert wilshere["assist_player"] == "Alexis Sánchez"


def test_raw_layer_applies_no_exclusions(shots: pd.DataFrame) -> None:
    """Penalties and own goals are dropped in PR 3, not here.

    `data/raw/` is what Understat said, not what we think is useful. If ingestion
    started filtering, a later decision to keep penalties would mean re-scraping.
    """
    assert "Penalty" in set(shots["situation"])
    assert "OwnGoal" in set(shots["result"])


def test_parse_reads_a_directory_of_match_files(tmp_path: Path) -> None:
    (tmp_path / "match_9999.json").write_text(
        FIXTURE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    frame = ingest.parse(json_dir=tmp_path)
    assert len(frame) == 5
    assert (frame["season"] == 2014).all()


def test_parse_filters_to_the_requested_season_range(tmp_path: Path) -> None:
    (tmp_path / "match_9999.json").write_text(
        FIXTURE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    frame = ingest.parse(json_dir=tmp_path, first_season=2015, last_season=2025)
    assert frame.empty


def test_parse_says_what_to_do_when_nothing_is_cached(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make scrape"):
        ingest.parse(json_dir=tmp_path)


def test_scrape_retries_a_season_that_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """One timed-out request must not cost a forty-minute run."""
    calls: list[str] = []

    def flaky(season_id: str, delay: float = 0.3) -> int:
        calls.append(season_id)
        if len(calls) < 3:
            raise ConnectionError("context deadline exceeded")
        return 380

    monkeypatch.setattr(ingest, "fetch_season", flaky)
    monkeypatch.setattr(ingest.time, "sleep", lambda _: None)

    ingest.scrape(season_ids=["2022-2023"], backoff=0)
    assert calls == ["2022-2023"] * 3


def test_scrape_gives_up_after_the_last_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retrying forever would hide a real outage behind an apparently-working run."""

    def always_fails(season_id: str, delay: float = 0.3) -> int:
        raise ConnectionError("understat is down")

    monkeypatch.setattr(ingest, "fetch_season", always_fails)
    monkeypatch.setattr(ingest.time, "sleep", lambda _: None)

    with pytest.raises(ConnectionError, match="understat is down"):
        ingest.scrape(season_ids=["2022-2023"], attempts=3, backoff=0)


def test_season_ids_avoid_the_ambiguous_integer_form() -> None:
    """soccerdata reads a bare `2021` as 2020/21, silently losing 2021/22."""
    ids = config.seasons()
    assert len(ids) == len(set(ids)) == 12
    assert ids[0] == "2014-2015"
    assert ids[-1] == "2025-2026"
