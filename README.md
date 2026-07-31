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

## Status

| Phase | PRs | State |
| --- | --- | --- |
| 0 · Spec | — | done |
| 1 · Data & baseline | 1–3 | not started |
| 2 · Modelling | 4–8 | not started |
| 3 · Engineering | 9–11 | not started |
| 4 · Payoff | 12 | not started |
