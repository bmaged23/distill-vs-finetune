# Data and preprocessing

[← Back to the README](../README.md)

## The task

The model reads a command and returns what the user wants (the **intent**) and
the details in it (the **slots**).

*Proposed output format:*

```text
Input:  wake me up at nine am on friday
Output: {"intent":"alarm_set","slots":[{"name":"time","value":"nine am"},{"name":"date","value":"friday"}]}
```

The data is text only. There is no audio or speech recognition.

| Term | Meaning here |
|---|---|
| **Student** | The small model being trained |
| **Teacher** | The large model that labels sentences |
| **Fine-tuning** | The student learns from human labels |
| **Distillation** | The student learns from the teacher's labels |

Two kinds of distillation are compared, plus their combination:

- **Text (response-based):** the student learns the teacher's written answers.
- **Logit-based:** the student learns the teacher's probabilities for the answer
  tokens, compared with KL divergence, alone or combined with the text loss.
  This needs identical token IDs, which `Qwen3.5-9B` and `Qwen3.5-0.8B` have.

## Data

[MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive) by Amazon:
commands and questions for a voice assistant, in 52 locales. This project
uses `en-US` and `ar-SA`.

| Fact (per language) | Value |
|---|---|
| Sentences | 16,521 |
| Intents | 60 |
| Topics | 18 |
| Slot types | 55 |
| License | CC BY 4.0 |

What the analysis found (full report: `results/massive_report.html`):

- Intents are very uneven. In the raw training split the largest has 810
  examples and `cooking_query` has 4. `cooking_query` has no test examples.
- Most judges rejected the intent of 352 Arabic test sentences (11.8%).
- 237 Arabic test sentences (8.0%) also appeared in the raw training split.
- Four translator IDs produced most of the doubtful Arabic rows.

## Preprocessing

### Cleaning (done)

| Rule | Applies to |
|---|---|
| Unicode NFC, collapse spaces, remove Arabic diacritics, alef wasla to alef | All splits |
| Drop all rows from translators whose intents judges mostly rejected | Train |
| Drop rows whose intent or language most judges rejected | Train |
| Drop sentences that also appear in dev or test | Train |
| Drop conflicting intents, then duplicates | Train |
| Keep every row and list quality problems in `flags` | Dev and test |

| Language | Train before | Train after | Dev | Test |
|---|---|---|---|---|
| `en-US` | 11,514 | 11,407 | 2,033 | 2,974 |
| `ar-SA` | 11,514 | 9,367 | 2,033 (276 flagged) | 2,974 (395 flagged) |

### Formatting (done)

- Each answer is one line of JSON with the intent and slots.
- Every run uses the same prompt, listing 60 intents and 55 slot names.
- Qwen3 chat template with thinking mode off.
- The training loss covers the answer only.
- Batches are padded to their longest example.
- No lowercasing, stemming, stop-word removal or merging of Arabic letter
  variants. Rare intents are not rebalanced in the full training set.

| Set | Rows | Use |
|---|---|---|
| `core_train` | 4,000 (2,000 per language) | Runs B and C |
| `extra_train` | 4,000 (2,000 per language) | Added in run D |
| `all_train` | 20,774 | Run E |
| `dev` | 4,066 | Tuning and model choice |
| `test` | 5,948 | Final scores |
| `teacher_check` | 100 (from dev) | Teacher check |
| `teacher_confirm` | 100 (other dev rows) | Confirms prompt changes |
| `teacher_test` | 1,000 (from test) | Teacher reference |

`core_train` takes one row per intent in turn, so rare intents contribute all
they have. This choice uses human intent labels, in both B and C. `extra_train`
is a random sample of the remaining rows. Subset seed: 42.

The longest example is 615 tokens and the longest answer 84 tokens.

### Teacher labels

The teacher gets the shared prompt plus tagging rules in
`configs/teacher_guide.txt`. The student never sees these rules. They use human
labels: the slot notes and 12 examples come from training rows outside
`core_train` and `extra_train`, and were written after reviewing mistakes on the
first 100 dev sentences. Results must state this help.

| Run (10 per request) | Intent correct | Full answer correct | Slot F1 |
|---|---|---|---|
| First 100, no rules | 79% | 37% | 0.36 |
| First 100, with rules | 82% | 48% | 0.53 |
| New 100, with rules | 79% | 48% | 0.62 |
| First 100, final rules | 87% | 52% | 0.51 |
| New 100, final rules | 80% | 48% | 0.59 |

The final rules are fixed. Both sets of 100 informed or repeated this tuning, so
the teacher's score on `teacher_test` is the unbiased one.


- First test the teacher on 100 training or dev sentences (50 per language) and
  tune the prompt there. Never tune on test rows.
- Accept an answer only if it is valid JSON, uses allowed names, and each value
  appears word for word in the sentence.
- Retry an invalid answer once, then drop and count it.
- Keep wrong but valid answers. Human labels never correct teacher labels.
- Save progress so labeling can resume each day.

## Teacher check commands


Add your key to `.env` as `GROQ_API_KEY`. These commands send the 100 check
sentences, ten per request. Without `--send` the labeling script only prints the
first request.

```bash
for size in 10; do
  uv run --no-project --python 3.12 --with pyyaml==6.0.4 python scripts/label_with_teacher.py \
    data/formatted/teacher_check.jsonl data/teacher/check_b$size.jsonl \
    --labels data/formatted/labels.json --batch-size $size --send
  python3 scripts/score_teacher.py data/formatted/teacher_check.jsonl \
    data/teacher/check_b$size.jsonl results/teacher_check_b$size.json data/teacher/errors_b$size.jsonl
done
```

A run stops after about 150,000 tokens (`--max-tokens`) or at a daily limit, and
the same command resumes it.
