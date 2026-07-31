# gunner-xg — Specification

## 1. Purpose

Build an xG model from raw shot data, evaluate it honestly, serve it, and use it to
analyse Arsenal.

The learning objective outranks the product objective. Where the two conflict — where
a library would do the thing in one line but skip the concept — do it the long way
once, then use the library.

## 2. The question the project answers

> Arsenal's strikers scored N goals from M shots. Was that good finishing, or good
> chance creation, or luck?

You cannot answer that without a per-shot probability. That's xG. Everything in this
repo exists to produce that number and then to interrogate it.

## 3. Ground rules

These exist because they are the rules people break, and breaking them produces a
model that looks great and is worthless.

1. **A baseline before a model.** PR 2 establishes the score to beat. Every later
   model reports its number against that baseline. No baseline, no claim.
2. **Split on time, never at random.** Train on older seasons, test on newer ones.
   A random shuffle lets the model learn from the future.
3. **The test set is touched once.** Tuning, feature selection and model choice happen
   against a validation set. The test set is opened at the end to report a number, and
   any decision made after looking at it must be written down as a caveat.
4. **`xG` from the source is not a feature.** Understat ships its own xG column. Using
   it is copying the answer. Drop it at ingestion; keep it only in a held-aside column
   used for *comparison* in PR 5.
5. **Accuracy is a banned metric.** ~10% of shots are goals, so "never a goal" scores
   90%. Use log loss and Brier score.
6. **Every number in a lesson is reproducible.** Seeded, committed, rebuildable from
   `data/raw/`.

## 4. Data

**Source:** Understat. Premier League, 2014/15 to present.

`soccerdata` fetches the pages — Understat uses TLS fingerprinting and cookies, and
that is not a fight worth picking — but **we do not use its `read_shot_events()`
DataFrame.** As of `soccerdata` 1.9.1 that parser silently drops `lastAction`
(`soccerdata/understat.py`), which PR 3 wants as its assist-type signal. Instead we
point the library's JSON cache at `data/raw/` and parse the files ourselves in
`src/gunner_xg/ingest.py`. Verified against a real pull in PR 1.

*Footgun:* `soccerdata` accepts a bare int for a season and reads `2021` as **2020/21**,
so `range(2014, 2026)` silently loses 2021/22. Always the `"2021-2022"` string form —
see `config.seasons()`.

**Layers:**

```
data/
  raw/
    understat/    # the bytes Understat served, one JSON per match. Immutable.
    shots.parquet # the same values transcribed to a column store. No decisions.
  processed/      # features, exclusions, encodings. Deletable and rebuildable.
```

Raw is expensive and irreplaceable (~4,500 requests), so it is frozen. Everything below
it is cheap local CPU, so it is disposable. If a number can't be regenerated from
`data/raw/` by running code in this repo, it doesn't go in a lesson.

**Fields that matter** — counts below are the full 2014/15–2025/26 pull:

| Understat JSON | our raw column | Notes |
| --- | --- | --- |
| `X`, `Y` | `location_x`, `location_y` | Normalised to 0–1. `X=1` is the attacking goal line. `Y=0.5` is the centre. |
| `result` | `result` | `MissedShots`, `BlockedShot`, `SavedShot`, `Goal`, `ShotOnPost`, `OwnGoal` |
| `shotType` | `body_part` | `RightFoot`, `LeftFoot`, `Head`, `OtherBodyPart` |
| `situation` | `situation` | `OpenPlay`, `FromCorner`, `SetPiece`, `DirectFreekick`, `Penalty` |
| `lastAction` | `last_action` | What immediately preceded the shot — the assist-type signal. **33 distinct values with a very long tail** (`Pass` and `Cross` dominate; `Punch`, `Error`, `FormationChange` appear a handful of times). Encoding that tail is a PR 3 decision. |
| `player_assisted` | `assist_player` | Null for roughly a quarter of shots — the only nullable column |
| `xG` | `understat_xg` | **The source's own model. Not a feature.** Renamed at the ingestion boundary so it cannot be swept into a feature matrix by accident; kept only for the PR 5 comparison. |

Values are transcribed **exactly as Understat writes them** — `MissedShots` stays
`MissedShots`. Tidying them up is a transformation, and transformations live in PR 3.

**The target:** `is_goal = (result == "Goal")`. Own goals are excluded from the dataset
entirely — they're credited to the wrong team and aren't shot attempts in any useful
sense.

**Penalties:** convert at roughly 76% regardless of anything a model can see. Left in,
they dominate the high-xG end and teach the model nothing. **Exclude them from the
model and say so in the README.** If you want them, handle them as a constant.

Both exclusions happen when `data/processed/` is built in PR 3, **not at ingestion**.
`data/raw/` records what Understat said; changing our minds about penalties later must
never cost another scrape.

## 5. Stack

| Layer | Choice |
| --- | --- |
| Python | 3.12 via `uv` (newer versions may lack wheels for LightGBM/SHAP) |
| Deps | `uv`, with `pyproject.toml` |
| Data | `pandas`, `pyarrow` (Parquet), `duckdb` for querying |
| ML | `scikit-learn` first, `lightgbm` from PR 7, `shap` from PR 8 |
| Charts | `matplotlib` |
| API | `fastapi`, `pydantic` |
| UI | Next.js, inline SVG pitch |
| Quality | `ruff`, `pytest` |

---

## 6. The PR ladder

Each PR: one concept, one lesson file, one measurable outcome.

### Phase 1 — Data and the honest baseline

**PR 1 · Project scaffold + ingestion**
Set up `uv`, `pyproject.toml`, `ruff`, `pytest`, a `Makefile`. Write a script that
pulls every PL shot from 2014/15 onward into `data/raw/` as Parquet. Cache: if the
file exists, don't re-scrape.
*Outcome:* `make data` produces a Parquet file of **116,448 shots** — 12 seasons ×
380 matches × 25.5 shots per match. (The original estimate here was ~250k, which
would have meant 55 shots a match. Measured, not guessed.)
*Lesson:* raw vs. processed layers, and why transformations live in code rather than
in a notebook you ran once and closed.

**PR 2 · EDA and the baseline**
A notebook: total shots, overall conversion rate, conversion by distance bucket, by
body part, by situation. Then the dumbest model that could work — predict the league
average conversion rate for every shot — scored with log loss and Brier score.
*Outcome:* a number written into the lesson file. That's the bar.
*Lesson:* base rates, class imbalance, and why accuracy is banned.

**PR 3 · Feature engineering**
- `distance` — metres to the centre of the goal. Convert the 0–1 coords using a
  105m × 68m pitch.
- `angle` — the angle the goalmouth subtends from the shot location. This is the
  feature that does most of the work, and deriving it is the point.
  *Hint: goal width 7.32m; it falls out of two arctans, or one `atan2`. Draw it first.*
- `is_header`, `is_open_play`, `situation`, `last_action` (encoded).
*Outcome:* `data/processed/shots.parquet` with a documented feature contract.
*Lesson:* leakage. Rule 4 above, and the wider habit of asking "would I actually know
this value at the moment the shot is struck?"

### Phase 2 — Modelling

**PR 4 · Logistic regression**
Two features: distance and angle. Time-based split — train ≤2021/22, validate
2022/23, test 2023/24 onward.
*Outcome:* beats the PR 2 baseline on log loss.
*Lesson:* what a train/validation/test split is for, why the split is chronological
here, and what log loss and Brier score actually measure.

**PR 5 · Calibration** ← the most important PR in the repo
Reliability curve: bucket predictions into deciles, plot predicted probability against
observed conversion rate. Then compare your curve against Understat's own `xG` column
on the same test set.
*Outcome:* a calibration plot committed to `docs/`.
*Lesson:* calibration vs. discrimination. A model can rank shots perfectly and still
be badly wrong about magnitudes — and for xG, magnitudes are the entire product.

**PR 6 · Cross-validation and tuning**
K-fold vs. time-series CV. Tune regularisation against validation only.
*Lesson:* every peek at the test set spends a little of its honesty.

**PR 7 · Gradient boosting**
LightGBM, same split, same metrics, plus the extra categorical features.
*Outcome:* an honest delta against PR 4 — including if it's small.
*Lesson:* when model complexity pays for itself and when good features already got
you there. Write up whichever result you actually get.

**PR 8 · Interpretability**
SHAP values and partial dependence plots.
*Outcome:* a written answer to "does the model believe things a football fan believes?"
— e.g. is a header from six yards rated below a footed shot from the same spot?
*Lesson:* interrogating a model instead of trusting its score. Domain knowledge as a
validation tool.

### Phase 3 — Engineering

**PR 9 · Reproducibility**
Pinned seeds, versioned model artifacts, an eval-report JSON emitted per training run.
*Lesson:* the six-month test — can you regenerate today's exact number later?

**PR 10 · Serving**
FastAPI, `POST /xg`, Pydantic schema for a shot.
*Lesson:* train/serve skew. The feature code that runs at training must be the same
code that runs at inference, or the API will quietly disagree with the notebook.

**PR 11 · UI**
Next.js. An SVG pitch: click a location, toggle foot/head and situation, watch the xG
update live. Plus shot maps — pick an Arsenal player and season, see every shot placed
and coloured by xG.

### Phase 4 — The payoff

**PR 12 · Arsenal finishing analysis**
Per player: total xG vs. actual goals. Then the real question — a player is +4 goals
over expectation, so simulate their exact shot set 10,000 times and find where +4
falls in that distribution.
*Outcome:* a defensible answer to whether any Arsenal player is a genuinely elite
finisher on the available evidence.
*Lesson:* sampling variation. Most "clinical finisher" claims are small-sample
artifacts, and the same reasoning applies to every A/B test result you'll ever be
shown.

---

## 7. Definition of done

- `make data && make train && make eval` runs clean from a fresh clone
- Twelve lesson files in `docs/lessons/`, written by me, not generated
- The UI runs locally and returns a plausible xG for a click anywhere on the pitch
- The README states the model's test-set log loss next to the baseline's and
  Understat's

## 8. Explicitly out of scope

Player tracking, defender positions (Understat doesn't have them — that's StatsBomb
360 and a different project), goalkeeper modelling, live match ingestion, deployment
to a cloud host, any attempt to beat the betting market.
