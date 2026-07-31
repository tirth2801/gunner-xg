# 01 · Raw vs. processed data layers

**The problem it solves:** if you keep one copy of your data and transform it in
place, you can't fix a mistake without going back to the source. Pulling all twelve
seasons off Understat took about forty minutes. I don't want to spend forty minutes
every time I find a small bug in my data. Worse, the data I pull back might not be the
data I pulled the first time, and then I can't tell whether my numbers moved because I
fixed something or because the source changed underneath me.

**How it works:**

Three layers, and what sorts a file into one of them is not "did code produce it" —
code produces all of them. The test is: **does this file contain a decision someone
could reasonably reverse?**

- `data/raw/understat/match_*.json` — the JSON exactly as Understat sent it. Expensive
  to get (~4,500 requests), so I freeze it and never edit it.
- `data/raw/shots.parquet` — the same values in a Parquet file. This is just a format
  change. There is a right answer; if my parser writes something Understat didn't say,
  that's a bug. So it counts as raw even though my code made it.
- `data/processed/shots.parquet` — features, exclusions, encodings. This is where I'm
  allowed to tamper with the data. Dropping own goals has no right answer, it's a
  judgment call, and I might reverse it. Decisions live here. (PR 3.)

Two reasons this matters, and I only had the first one at the start:

1. **Speed.** Rebuilding from local JSON takes seconds instead of forty minutes.
2. **Attribution.** Because raw is frozen, a rebuild only changes one thing: my code.
   So if a number moves, I know why it moved. If I re-scraped instead, the data could
   have changed too, and I'd have two possible explanations and no way to separate
   them. This is the real reason. Speed is just what makes it comfortable.

The same logic explains why the exclusions SPEC asks for happen in PR 3 and not at
ingestion. Keeping 444 own goals I never use costs me some disk. Dropping 444 rows I
later want costs me a re-scrape. Those costs aren't symmetric, so I keep everything and
discard at modelling time.

Transformations also live in `src/` rather than in a notebook. A notebook's output
depends on the order you ran the cells in, and that order isn't saved anywhere — so the
code that produced a number stops existing once you close it. `make data` runs in a
fresh process whose only inputs are files on disk and code in git, so the same inputs
give the same output. It also means the parser can be tested (13 tests) and imported,
which PR 10 needs when the same feature code has to run behind the API.

**What I actually did:**

`make data` pulls every Premier League shot from 2014/15 to 2025/26 into `data/raw/`:
**116,448 shots** across 4,560 matches, 175 MB of JSON. 10.59% of those shots are goals.
1,164 are penalties and 444 are own goals, all still in raw.

I proved the layering actually works by deleting `data/raw/shots.parquet` and running
`make rebuild`. It came back identical, in seconds, with no network.

Two things I got wrong on the way:

- SPEC said this PR should produce ~250k shots. It produces 116,448. 250k would mean 55
  shots a match and the real rate is 25.5, so the estimate was just wrong. I only
  trusted the smaller number because the other figures agreed with SPEC — 10.59%
  conversion against a predicted ~10%, 80% penalty conversion against a predicted 76%,
  380 matches in all twelve seasons.
- SPEC said own goals are "excluded from the dataset entirely." That's singular, and
  this whole PR is about there being three datasets. I hadn't noticed the ambiguity
  until something had to physically write a file.

**What surprised me:** that ingestion was worth splitting into three layers at all. I
would have written it as one step. And the Jupyter thing — that if the kernel dies you
can't just re-run one cell, you have to run everything from the start, because the
state that made it work is gone.

**Still fuzzy:**

- The notebook problem. I understand that a notebook's output depends on execution
  history and that the history isn't saved, but that was explained to me, I didn't work
  it out. I'd want to actually get burned by it once before I'd say I own it.
- What any of this data is *for*. I've ingested it and I can describe its shape, but I
  don't yet know how it becomes a model. That's PR 2 onwards.
