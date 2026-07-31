# gunner-xg

Build an Expected Goals (xG) model from scratch — then use it to find out whether
Arsenal's finishing is actually good, or just lucky.

This repo is a **learning project**. The goal is not to produce the world's best xG
model (Understat and StatsBomb already did that). The goal is for me — a software
engineer with essentially no ML background — to learn applied machine learning by
building one end to end, on data I actually care about.

Every PR teaches one concept. Every PR ships a `docs/lessons/NN-*.md` written in my
own words. If I can't write the lesson, I didn't learn the thing.

## What it will do when finished

- Predict the probability that any given shot becomes a goal
- Serve that prediction over an API
- Put an interactive pitch in front of it — click a spot, pick a body part, see the xG
- Answer the real question: when a player outperforms xG, is that skill or noise?

## Where to start

Read [`SPEC.md`](SPEC.md). It defines the full PR ladder, the data model, and the
rules that keep this honest.

## Quickstart

```sh
make install   # uv sync
make data      # scrape Understat -> data/raw/  (slow the first time, then cached)
make check     # ruff + pytest
```

`make data` is resumable. Interrupt it and run it again — anything already downloaded
is read from disk.

## Data

**116,448 Premier League shots** from Understat — 12 complete seasons, 2014/15 to
2025/26, 4,560 matches. 10.59% of them are goals.

Stored in three layers:

| Path | What it is | Rebuildable? |
| --- | --- | --- |
| `data/raw/understat/match_*.json` | The bytes Understat served. Never edited. | Only by re-scraping |
| `data/raw/shots.parquet` | The same values, transcribed to a column store. No filtering, no derived fields. | Yes, offline — `make rebuild` |
| `data/processed/shots.parquet` | Features, exclusions, encodings. *(PR 3)* | Yes, from raw |

All of `data/` is gitignored. Nothing in a lesson is allowed to be a number you can't
regenerate from `data/raw/`.

Two things worth knowing about the raw layer:

- **Understat's own xG is renamed to `understat_xg` at ingestion.** It is never a
  feature — using it would be copying the answer. It survives only so PR 5 can compare
  our calibration against theirs. `tests/test_ingest.py` enforces the rename.
- **Nothing is filtered out.** Penalties and own goals are still in there. They get
  excluded when the *model* dataset is built in PR 3, because raw is a record of what
  the source said, not of what we currently think is useful.

## Status

| Phase | PRs | State |
| --- | --- | --- |
| 0 · Spec | — | done |
| 1 · Data & baseline | 1 | ✅ ingestion |
| | 2–3 | not started |
| 2 · Modelling | 4–8 | not started |
| 3 · Engineering | 9–11 | not started |
| 4 · Payoff | 12 | not started |
