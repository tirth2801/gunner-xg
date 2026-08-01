"""Pull every Premier League shot from Understat into `data/raw/`.

Two steps, deliberately separate:

  scrape()  network -> data/raw/understat/match_*.json   (slow, cached, immutable)
  parse()   data/raw/understat/*.json -> data/raw/shots.parquet   (fast, offline)

The split is the point. The scrape is the only thing that can't be repeated
cheaply or deterministically, so its output is frozen exactly as it arrived. The
transcription to Parquet is pure code, so it can be thrown away and rebuilt any
time the parser changes - without asking Understat for the same 4,500 pages again.

We use `soccerdata` for the fetching (it handles Understat's TLS fingerprinting,
cookies and retries) but write our own parser, because soccerdata's
`read_shot_events()` drops `lastAction` - the field PR 3 wants as its assist-type
signal. Its on-disk JSON cache keeps the full record, so we point that cache at
`data/raw/` and read the files ourselves.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from gunner_xg import config

log = logging.getLogger(__name__)

# Understat serves every value as a string. This is the contract we transcribe
# them into: column name -> pandas dtype. Nothing here is a modelling decision -
# no filtering, no renaming of *values*, no derived columns. Those belong in PR 3.
RAW_SHOT_SCHEMA: dict[str, str] = {
    "shot_id": "Int64",
    "match_id": "Int64",
    "season": "Int64",  # season start year: 2014 means 2014/15
    "date": "datetime64[ns]",
    "minute": "Int64",
    "team": "string",
    "opponent": "string",
    "is_home": "boolean",
    "player": "string",
    "player_id": "Int64",
    "assist_player": "string",
    "last_action": "string",
    "location_x": "Float64",  # 0-1, 1.0 is the attacking goal line
    "location_y": "Float64",  # 0-1, 0.5 is the centre of the pitch
    "body_part": "string",  # raw: RightFoot / LeftFoot / Head / OtherBodyPart
    "situation": "string",  # raw: OpenPlay / FromCorner / SetPiece / ...
    "result": "string",  # raw: Goal / SavedShot / MissedShots / BlockedShot / ...
    "understat_xg": "Float64",
}

# SPEC rule 4: Understat ships its own xG model and using it as a feature is
# copying the answer. We keep the column - PR 5 compares our calibration against
# it - but rename it here, at the boundary, so it can never be mistaken for one
# of ours further downstream. `tests/test_ingest.py` enforces the rename.
SOURCE_XG_FIELD = "xG"
SOURCE_XG_COLUMN = "understat_xg"


def _as_int(value: object) -> int | None:
    """Understat sends ints as strings; missing values as null or an empty string."""
    if value is None or value == "":
        return None
    return int(value)


def _as_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _as_str(value: object) -> str | None:
    if value is None or value == "":
        return None
    return str(value)


def parse_shot(shot: dict) -> dict:
    """Transcribe one raw Understat shot record into our raw-layer contract.

    Written out field by field rather than as a dict comprehension so the mapping
    from their names to ours is readable, and so the one deliberate deviation -
    `xG` -> `understat_xg` - is impossible to miss.
    """
    is_home = shot["h_a"] == "h"
    home_team = _as_str(shot["h_team"])
    away_team = _as_str(shot["a_team"])

    return {
        "shot_id": _as_int(shot["id"]),
        "match_id": _as_int(shot["match_id"]),
        "season": _as_int(shot["season"]),
        "date": shot["date"],
        "minute": _as_int(shot["minute"]),
        "team": home_team if is_home else away_team,
        "opponent": away_team if is_home else home_team,
        "is_home": is_home,
        "player": _as_str(shot["player"]),
        "player_id": _as_int(shot["player_id"]),
        "assist_player": _as_str(shot["player_assisted"]),
        "last_action": _as_str(shot["lastAction"]),
        "location_x": _as_float(shot["X"]),
        "location_y": _as_float(shot["Y"]),
        "body_part": _as_str(shot["shotType"]),
        "situation": _as_str(shot["situation"]),
        "result": _as_str(shot["result"]),
        SOURCE_XG_COLUMN: _as_float(shot[SOURCE_XG_FIELD]),
    }


def parse_match(payload: dict) -> list[dict]:
    """Every shot in one cached `match_*.json`, home side then away side."""
    shots = []
    for side in ("h", "a"):
        for shot in payload["shots"].get(side, []):
            shots.append(parse_shot(shot))
    return shots


def to_frame(records: Iterable[dict]) -> pd.DataFrame:
    """Apply the raw-layer schema: fixed column order, explicit nullable dtypes."""
    frame = pd.DataFrame(list(records), columns=list(RAW_SHOT_SCHEMA))
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d %H:%M:%S")
    return frame.astype(RAW_SHOT_SCHEMA).sort_values(["date", "match_id", "minute"])


def _client(season_ids: list[str], delay: float):
    # Imported here rather than at module scope because `soccerdata` writes config
    # banners to the log the moment it loads, and everything downstream imports this
    # module for `load_raw_shots` - which touches no network and should stay quiet.
    import soccerdata as sd

    client = sd.Understat(
        leagues=config.LEAGUE,
        seasons=season_ids,
        data_dir=config.UNDERSTAT_JSON_DIR,
    )
    # soccerdata leaves Understat unthrottled. We are pulling ~4,500 pages from a
    # free site that owes us nothing, so we slow ourselves down on the way out.
    client.rate_limit = delay
    return client


def fetch_season(season_id: str, delay: float = 0.3) -> int:
    """Download every match page for one season. Returns the number of matches."""
    client = _client([season_id], delay)
    schedule = client.read_schedule()
    # We want the side effect (JSON on disk), not the return value - this is the
    # public call that walks the season one match page at a time.
    client.read_shot_events()
    return len(schedule)


def scrape(
    season_ids: list[str] | None = None,
    delay: float = 0.3,
    attempts: int = 5,
    backoff: float = 5.0,
) -> Path:
    """Fetch every match page for the given seasons into the raw JSON cache.

    Retries a season on failure, because a single flaky request should not cost a
    forty-minute run. Understat times a request out every few thousand pages, and
    without this the whole scrape dies on it.

    Retrying a *season* rather than a request is deliberate and is only reasonable
    because of the cache: everything already on disk is skipped, so a retry costs
    one cheap pass over the completed matches and resumes exactly where it stopped.
    """
    season_ids = season_ids or config.seasons()
    config.UNDERSTAT_JSON_DIR.mkdir(parents=True, exist_ok=True)

    for season_id in season_ids:
        for attempt in range(1, attempts + 1):
            try:
                matches = fetch_season(season_id, delay)
                log.info("season %s: %d matches", season_id, matches)
                break
            except Exception as exc:  # noqa: BLE001 - any failure is worth retrying
                if attempt == attempts:
                    raise
                pause = backoff * attempt
                log.warning(
                    "season %s failed (attempt %d/%d): %s - retrying in %.0fs",
                    season_id,
                    attempt,
                    attempts,
                    exc,
                    pause,
                )
                time.sleep(pause)

    return config.UNDERSTAT_JSON_DIR


def parse(
    json_dir: Path | None = None,
    first_season: int = config.FIRST_SEASON,
    last_season: int = config.LAST_SEASON,
) -> pd.DataFrame:
    """Rebuild the shot table from the raw JSON cache. No network, deterministic."""
    json_dir = json_dir or config.UNDERSTAT_JSON_DIR
    paths = sorted(json_dir.glob("match_*.json"))
    if not paths:
        raise FileNotFoundError(
            f"No match JSON in {json_dir}. Run `make scrape` (or `make data`) first."
        )

    records: list[dict] = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        records.extend(parse_match(payload))

    frame = to_frame(records)
    in_range = frame["season"].between(first_season, last_season)
    return frame.loc[in_range].reset_index(drop=True)


def build(delay: float = 0.3, skip_scrape: bool = False) -> Path:
    """`make data`: scrape what's missing, then rebuild `data/raw/shots.parquet`.

    The Parquet is always rewritten. It is cheap to produce and derived entirely
    from the JSON, so keeping a stale one around to save a few seconds would only
    ever cause confusion about which version of the parser produced it.
    """
    if not skip_scrape:
        scrape(delay=delay)

    frame = parse()
    config.RAW_SHOTS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(config.RAW_SHOTS_PARQUET, index=False)
    log.info("wrote %d shots to %s", len(frame), config.RAW_SHOTS_PARQUET)
    return config.RAW_SHOTS_PARQUET


def load_raw_shots(path: Path | None = None) -> pd.DataFrame:
    """Read the raw shot table. The one way anything downstream should open it."""
    return pd.read_parquet(path or config.RAW_SHOTS_PARQUET)
