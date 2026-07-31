"""Paths and constants shared across the project.

Everything here is deliberately boring and importable without side effects, so a
notebook, a test and the CLI all agree on where the data lives.
"""

from pathlib import Path

# The repo root, found by walking up from this file: src/gunner_xg/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"

# Layer 1: the bytes Understat served us. Immutable, never edited, never rebuilt.
RAW_DIR = DATA_DIR / "raw"
UNDERSTAT_JSON_DIR = RAW_DIR / "understat"

# Layer 2: a faithful transcription of layer 1 into a columnar format. No
# decisions applied - same values, different container. Deletable, because
# `make data` rebuilds it from layer 1 without touching the network.
RAW_SHOTS_PARQUET = RAW_DIR / "shots.parquet"

# Layer 3: features, exclusions, encodings. Built in PR 3.
PROCESSED_DIR = DATA_DIR / "processed"

LEAGUE = "ENG-Premier League"

FIRST_SEASON = 2014
LAST_SEASON = 2025


def seasons(first: int = FIRST_SEASON, last: int = LAST_SEASON) -> list[str]:
    """Season identifiers for soccerdata, as explicit "YYYY-YYYY" strings.

    Always use this form. soccerdata accepts a bare int, but reads `2021` as the
    2020/21 season rather than 2021/22 - so `range(2014, 2026)` silently gives
    you eleven seasons with 2020/21 listed twice and 2021/22 missing entirely.
    """
    return [f"{year}-{year + 1}" for year in range(first, last + 1)]
