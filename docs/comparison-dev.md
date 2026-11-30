# Fine-tuning against distillation: dev comparison

Measured 2026-11-30, one seed per method, 4,066 dev rows against human labels.
All four methods trained `Qwen3.5-0.8B` on the same 3,945 sentences. These are
not test results. Data: `results/comparison_dev_seed1.json` (scores) and
`results/comparison_analysis_seed1.json` (error analysis, made by
`scripts/analyze_comparison.py`).

## Scores

| Method | Intent correct | Full answer correct | Slot F1 |
|---|---|---|---|
| B: fine-tuning | 77.6% | 56.0% | 0.703 |
| C-combined | 71.4% | 35.6% | 0.496 |
| C-logit | 71.2% | 35.8% | 0.497 |
| C-text | 71.1% | 35.5% | 0.496 |

## What kind of answers each method gives

| Method | Fully correct | Right intent, wrong details | Wrong intent | Unusable |
|---|---|---|---|---|
| B | 2,277 | 877 | 833 | 79 |
| C-text | 1,442 | 1,449 | 1,085 | 90 |
| C-logit | 1,455 | 1,440 | 1,040 | 131 |
| C-combined | 1,447 | 1,457 | 1,066 | 96 |

Most of the gap in full answers comes from the details (slots). Slot recall is
0.69 for B and about 0.48 for the distilled methods, while all of them give a
similar number of slots per sentence (0.93 to 0.95, humans 0.99).

## The distilled models share the teacher's mistakes

- On the training sentences, the teacher matched the human labels on 78.8% of
  intents and 43.2% of full answers (usable answers only).
- Of the wrong intents on dev, 46% to 48% in the distilled methods are a
  confusion the teacher also made at least 3 times in training. For B it is 21%.
- Example: C-combined answers `cooking_query` for `cooking_recipe` 36 times; the
  teacher made the same swap 37 times in training.
- Slots the teacher often missed are slots the distilled models miss:

| Slot (dev count) | B recall | C-combined recall | Teacher on training |
|---|---|---|---|
| `food_type` (102) | 0.68 | 0.21 | 0.29 |
| `event_name` (320) | 0.63 | 0.36 | 0.31 |
| `timeofday` (97) | 0.72 | 0.34 | 0.53 |
| `transport_type` (107) | 0.91 | 0.46 | 0.51 |
| `date` (674) | 0.86 | 0.62 | 0.54 |

This is an association in one run. It does not prove the teacher's labels are the
only cause.

## Where distillation does better

- Of the 49 intents with at least 20 dev rows, B is ahead on 31, C-combined on 11
  and 7 are equal.
- C-combined is slightly ahead on, for example, `transport_taxi`, `play_music`,
  `alarm_query` and `qa_factoid` (about 4 to 7 points).
- C-combined is right on 215 sentences where B is wrong; B is right on 465 where
  C-combined is wrong.

## Between the distilled methods

Intent and full-answer scores differ by under 0.4 points, which one run cannot
separate. C-logit and C-combined give identical answers more often (77%) than
either does with C-text (65% to 68%).

## Cost

Each method took about 104 minutes on one T4 with a 7.6 GB peak. Logit and
combined distillation also need the saved probabilities (about 71 MB against
10 MB of text answers). Distillation used no human labels for the training
targets, apart from the examples in the teacher's tagging rules.
