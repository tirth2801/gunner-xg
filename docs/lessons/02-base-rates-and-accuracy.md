# 02 · Base rates, class imbalance, why accuracy lies

**The problem it solves:** a model score on its own tells you nothing. "Log loss 0.29"
is not a fact about anything until there's something to compare it to. And the obvious
thing to compare it against — how often is it right — is not just weak here, it's
actively wrong, and it will tell you a useless model is a good one.

**How it works:**

About one shot in ten goes in. 9.93% across the whole modelled population. That single
number causes both halves of this lesson.

**Why accuracy is banned.** If I build a "model" that says *not a goal* to every shot,
it's right 90% of the time. But that 90% is just the data telling me most shots don't go
in. It's really not proving anything. It's a fact about football, not about my model.

The half I couldn't work out on my own — and had to be told — is why a *good* model
barely scores better than that. Accuracy needs a yes or no, so it rounds everything at
0.5. If all I know is that a shot is from inside six metres, it's about 43%, and 43% is
the *correct* answer — line up a hundred of them and about forty go in. But 43% rounds
down to "not a goal", the same answer the useless model gives. Almost nothing in open
play is ever above 0.5. So accuracy forces an honest model to answer "no goal" to
basically every shot in the dataset, which makes it almost the same useless model. On
2022/23, Understat's own model gets 90.36% and "never a goal" gets 89.85% (notebook §2).

Accuracy throws away the probability. The probability is the entire product. Nobody
needs to be told whether a shot was a goal — they watched it.

**Log loss.** Also explained to me rather than worked out. It's a fine for being
surprised. Before each shot you say a number, then you pay a fine based on the
probability you gave to whatever actually happened. Said 90% and it went in: 0.11. Said
10% and it went in: 2.30. Said 0% and it went in: infinity, because you called it
impossible. Log loss is the average fine. Lower is better.

The logarithm is there to make certainty expensive. That's the point of it — a model
that says 0.02 to everything from range looks great almost every time and then gets
destroyed by the one that flies in.

Brier score is the same idea with a gentler temper — `(said − happened)²`, worst case
1.0 instead of infinity. Report both.

**The baseline.** Take the proportion of training shots that were goals, predict that
for every shot forever. It never looks at the shot. That's deliberate: if a model can't
beat a constant it hasn't found anything.

It's fitted on the training seasons only, never on all twelve. For a constant this
barely matters — fitting on everything moves the validation score by 0.00006 — and
that's exactly why I did it strictly now. The leak is invisible at this scale, so
nothing about today's numbers would stop me being sloppy later. The habit is the point.

**Improvements are measured against the headroom, not against zero.** This is the part I
would have got wrong. A model at 0.29 against a baseline of 0.32842 sounds like a 12%
improvement, which sounds like nothing. But the floor isn't zero — football is genuinely
random, and even a perfect model has to sit and watch a 40% chance either go in or not.

Notebook §7 puts numbers on it. Understat's own xG puts the floor around **0.252**, so
the room available to win is **0.076**, not 0.328 — and a model at 0.29 has taken half of
everything there is. A crude distance-only lookup table, no fitting at all, already gets
**38%** of it.

Percentage improvements in a metric with an unknown floor are meaningless. Find the floor
first.

**What I actually did:**

`make baseline` fits the base rate on 2014/15–2021/22 and scores it on 2022/23:

| | log loss | Brier |
| --- | --- | --- |
| Baseline — 9.753% for every shot | **0.32842** | **0.09120** |

That's the bar. Every later model reports against it.

Penalties and own goals come out first — 1,164 penalties converting at 80% would have
been the highest-xG shots in the data by a mile and would have taught the model only
that the penalty spot is a good place to shoot from. That leaves 114,840 shots at 9.93%.
The exclusions are applied in memory, not written to disk, because `data/processed/` is
PR 3's job (lesson 01).

The test seasons stayed shut, including in the EDA. `dataset.Split` has no `.test`
attribute at all, so you can't reach them without calling `open_test_set()` on purpose.
The conversion tables also stop at 2022/23, because those tables are the evidence PR 3
picks its features from — choosing features by looking at the held-out seasons is the
same leak arriving through a side door.

**What surprised me:**

The header table. Headers convert at 10.74% and feet at about 9.6%, so headers look more
dangerous. They're not. The average header is taken from 9.6m and the average footed
shot from 19.6m — nobody heads it from thirty yards. Control for distance and it flips
completely: 34% vs 50% inside six metres, 9.5% vs 23% from 6–12m. Headers are worse at
every distance and better overall, both true at once.

So the `body_part` column was never measuring heading. It was measuring proximity to
goal, wearing a disguise.

That's the argument for building a model instead of a lookup table. One column answers
"what happened to shots like this in *one* respect". A model can hold distance and body
part at the same time. Every single-column table in my notebook is confounded by every
column it doesn't condition on — including the situation table I looked at right before
and believed.

It generalises, which is the bit I actually care about. Support tickets resolved over
live chat take 4 hours and email takes 31, so chat looks 8x faster. But the easy tickets
are the ones that go to chat. They'd have been resolved fast over email too. The channel
was never doing the work, it just happened to be correlated with the thing that was.

**Still fuzzy:**

- The 0.5 threshold and why an honest model barely wins on accuracy. That was explained
  to me, I didn't derive it. I follow the argument but I'd want to see it bite once.
- Log loss. Same — I asked for it from scratch. I can use the "fine for being surprised"
  picture and I understand why it's a logarithm, but I couldn't have reconstructed it.
  I also can't yet read a log loss number and have any feel for whether it's good, which
  is precisely why the baseline exists.
- The oracle floor. I guessed the perfect model would score 0.5, which confused a
  probability with a log loss — different units. I did get that the floor isn't zero and
  why, but the 0.252 estimate came from Understat, not from me. PR 5.
- Why 9.753% is provably the *best* possible constant. There's a test asserting no other
  fixed number beats it, and I believe the test, but I couldn't prove it.
