# Working agreement for this repo

Read `SPEC.md` before doing anything here.

## What this repo is

A learning project. The owner is an experienced Python/fullstack engineer with
**close to zero ML/DS background**, building an xG model to learn applied machine
learning. The model is the excuse; the learning is the deliverable.

## How to work here

**Teach, don't just deliver.** The engineering is not the hard part for this user and
handing them finished ML code defeats the purpose. For anything involving statistics,
modelling, or evaluation:

- Explain the concept before writing the code, in a few sentences, concretely.
- Say what the alternatives were and why this one.
- Prefer the explicit version over the clever one-liner. `for` loops that show the
  computation beat vectorised code that hides it — at least the first time.
- When there's a decision to make (which metric, which split, how to encode a
  categorical), put it to the user rather than picking silently. Those decisions are
  the curriculum.

**Don't skip ahead.** One PR at a time, in the SPEC order. Later PRs depend on
concepts established in earlier ones. If the user asks for something from PR 7 while
on PR 3, say what it depends on.

**Every PR ships a lesson.** `docs/lessons/NN-topic.md`, written by the user in their
own words. Claude may review it, correct it, or push back on a vague explanation —
but should not write it for them. Offer to check their understanding instead.

**Standard engineering work is fair game.** Scaffolding, scrapers, the FastAPI layer,
the Next.js UI, tests, tooling — just build those normally. The teaching constraint
applies to the ML, not to the plumbing.

## Rules that must not be broken

From `SPEC.md` §3 — these are load-bearing:

1. Baseline before model
2. Chronological splits, never random
3. The test set is touched once
4. Understat's own `xG` column is never a feature
5. Accuracy is a banned metric — log loss and Brier score only
6. Every number in a lesson must be reproducible from `data/raw/`

If the user asks for something that violates one of these, flag it and explain the
consequence before proceeding.

## Conventions

- Python 3.12, managed with `uv`
- `ruff` for lint and format, `pytest` for tests
- `data/` is gitignored in full — raw data is never committed
- Notebooks are for exploration; anything that produces a committed number gets
  promoted into `src/`
