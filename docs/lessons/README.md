# Lessons

One file per PR: `NN-topic.md`. Written by me, in my own words, after the code works.

The test is simple — if I can't explain the concept here without looking it up, I
didn't learn it, and the PR isn't done.

## Template

```markdown
# NN · <concept>

**The problem it solves:** what goes wrong if you don't know this.

**How it works:** the explanation, in my own words. Plain language over notation.

**What I actually did:** the concrete thing in this PR, with the numbers I got.

**What surprised me:** the bit that didn't match my intuition. Often the most
valuable line in the file.

**Still fuzzy:** what I'd have to look up if asked tomorrow.
```

That last section is not a failure — it's the honest record of where to come back to.

## Planned

| # | Concept | PR | |
| --- | --- | --- | --- |
| [01](01-raw-vs-processed.md) | Raw vs. processed data layers | 1 | ✅ |
| [02](02-base-rates-and-accuracy.md) | Base rates, class imbalance, why accuracy lies | 2 | ✅ |
| 03 | Feature engineering and leakage | 3 | |
| 04 | Train/validation/test, chronological splits, log loss | 4 | |
| 05 | Calibration vs. discrimination | 5 | |
| 06 | Cross-validation and honest tuning | 6 | |
| 07 | Trees vs. linear models — when complexity pays | 7 | |
| 08 | Interpretability with SHAP | 8 | |
| 09 | Reproducibility and model versioning | 9 | |
| 10 | Train/serve skew | 10 | |
| 11 | Presenting probabilities without misleading people | 11 | |
| 12 | Sampling variation — skill or noise? | 12 | |
