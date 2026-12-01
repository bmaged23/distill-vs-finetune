# Experiments and results

[← Back to the README](../README.md)

## Test results at a glance

![Animated bar chart: fine-tuning reaches 77.4% correct intents and 56.8% fully correct answers; the three distillation methods about 69.5% and 36%](../results/charts/test_scores.svg)

![Animated bar chart: every method scores higher in English than in Arabic](../results/charts/test_languages.svg)

## How training and evaluation work

![Animated training flow: the same 3,945 sentences train one student with human labels and three students from the teacher](assets/training-flow.svg)

![Animated evaluation flow: dev set, vLLM check, test set, then the winner is published](assets/evaluation-flow.svg)

## Experiments

B and C use the **same 4,000 sentences** (`core_train`).

| Run | Student training data | Question |
|---|---|---|
| A. Baseline | None | Where does the student start? |
| B. Fine-tuned | 4,000 rows + human labels | What does fine-tuning give? |
| C. Distilled | Same rows + teacher labels | Can the teacher replace human labels? |
| D. Distilled, more data | C + 4,000 more rows labeled by the teacher | Does extra data help? |
| E. Fine-tuned, all data | 20,774 cleaned rows + human labels | How far do all the human labels go? |
| Reference | Teacher itself | How good is the teacher? |

If teacher answers are dropped, B and C are also compared on the rows they
share.

**Training (starting values in `configs/training.json`, not yet tuned):** LoRA
rank 16, 3 passes over the data, batch size 16, learning rate 0.0003 with
warm-up and linear decay, 3 random seeds, fp16 mixed precision, with gradient
checkpointing to fit GPU memory. Settings are
adjusted on the dev split only.

### Fair comparison rules

- Same student, prompt, LoRA settings, training steps and seeds for B and C.
- The test split is never used for training, tuning or choosing a model.
- D and E use more rows, so they are reported separately from B vs C.

## Evaluation

| Measure | What it tells us |
|---|---|
| **Exact match** (main score) | The intent and every slot are correct |
| Intent accuracy | How often the intent is right |
| Intent macro-F1 | Quality when every intent counts equally |
| Slot F1 | Quality of the extracted details |
| Valid JSON rate | How often the output can be used |
| Teacher label accuracy | How often training labels agree with humans |
| Cost | Human labels used, API tokens, GPU hours, peak memory |

- Report English and Arabic separately, as mean and spread over the seeds.
- Report dev and test both with all rows and without flagged rows.
- Students are scored on the full test split. The teacher reference uses
  500 test rows per language to stay within API limits, and the students are
  also compared with it on those same rows.
- Always guessing the most common intent scores 7.0% intent accuracy.

### Baseline on dev, earlier student `Qwen3-0.6B` (2026-11-28)

Untrained `Qwen/Qwen3-0.6B` on a Kaggle T4, 4,066 dev rows
(`results/qwen3-0.6b_baseline_dev.json`). The run took about 30 minutes.

| Language | Usable answers | Full answer correct | Intent correct | Intent macro-F1 | Slot F1 |
|---|---|---|---|---|---|
| English | 14.0% | 3.4% | 9.1% | 0.137 | 0.022 |
| Arabic | 6.7% | 0.5% | 2.9% | 0.041 | 0.012 |
| Both | 10.4% | 2.0% | 6.0% | 0.096 | 0.017 |

An answer is usable only if it has the right JSON shape, known intent and slot
names, and slot values found in the sentence. Unusable answers count as wrong.

### Fine-tuned run B on dev, earlier student `Qwen3-0.6B` (2026-11-29)

`Qwen/Qwen3-0.6B` with a LoRA adapter trained on `core_train` (4,000 rows, human
labels), 4,066 dev rows. Mean and standard deviation over seeds 1, 2 and 3
(`results/qwen3-0.6b_finetune_B_dev.json`).

| Language | Usable answers | Full answer correct | Intent correct | Intent macro-F1 | Slot F1 |
|---|---|---|---|---|---|
| English | 99.3 ± 0.1% | 62.1 ± 0.5% | 84.1 ± 0.3% | 0.826 ± 0.006 | 0.742 ± 0.001 |
| Arabic | 94.4 ± 0.4% | 45.3 ± 0.6% | 68.3 ± 0.5% | 0.676 ± 0.004 | 0.599 ± 0.003 |
| Both | 96.9 ± 0.2% | 53.7 ± 0.6% | 76.2 ± 0.4% | 0.752 ± 0.004 | 0.673 ± 0.001 |

Without the 276 flagged Arabic rows: both languages 55.9% full answers and 78.5%
intents; Arabic 48.8% and 72.0%.

Training took 59 to 64 minutes per seed on one T4, with a peak of 4.8 GB GPU
memory. The three seeds, with scoring, took 2 hours 30 minutes on two T4s.

### Test results

Runs B and C are measured: see [Results](../README.md#results). Runs D and E are future work.

## Measured results

### Open teacher comparison (measured 2026-11-29)

Because the API limit makes labeling slow, `notebooks/03_teacher_check.ipynb`
compares `Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-9B` on Kaggle on the same 100 check
sentences and rules (`scripts/label_local.py`). The better one becomes the
teacher if its scores are close to the Groq teacher's.

| Teacher, same 100 dev sentences | Intent correct | Full answer correct | Slot F1 | Seconds per sentence | Load |
|---|---|---|---|---|---|
| `openai/gpt-oss-120b` (Groq) | 87% | 52% | 0.51 | - | - |
| `Qwen/Qwen3.5-9B` | 83% | 48% | 0.53 | 2.6 | 160 s |
| `Qwen/Qwen3.5-4B` | 68% | 36% | 0.46 | 1.9 | 67 s |

Intent accuracy for Qwen3.5-9B was 88% in English and 78% in Arabic; for 4B,
82% and 54%. The whole Kaggle run took 743 seconds on two T4s, at no money cost.
Projected GPU session time for 5,200 sentences with 9B: about 3.8 hours
(`results/teacher_local_check.json`). One hundred sentences is a small sample.

### vLLM speed test (measured 2026-11-29)

`notebooks/04_vllm_test.ipynb` is the last test before labeling. It runs
Qwen3.5-9B with vLLM on the 100 check sentences, without and with prefix
caching, then checks `google/gemma-4-31B-it-qat-w4a16-ct` and
`cyankiwi/Qwen3.8-27B-AWQ-INT4` (a community 4-bit build) on 10 sentences. Ten
sentences measure speed and fit, not accuracy. It also runs `Qwen/Qwen3-8B`, whose
token IDs match the student's, on 100 sentences and saves its 50 most likely
tokens at each answer position, to prepare logit distillation. FlashAttention-2 does not support
the T4, so vLLM's Triton attention is used.

| Teacher setup, same 100 sentences | Intent correct | Full answer correct | Seconds per sentence |
|---|---|---|---|
| Qwen3.5-9B, transformers (earlier run) | 83% | 48% | 2.61 |
| Qwen3.5-9B, vLLM, no prefix caching | 84% | 48% | 1.13 |
| Qwen3.5-9B, vLLM, prefix caching | 84% | 48% | 0.40 |
| Qwen3-8B, vLLM, prefix caching | 75% | 39% | 0.19 |

Qwen3-8B saved top-50 probabilities for 98 usable answers (1.95 MB). Gemma 4 31B
and Qwen3.8 27B failed to start on two T4s with these settings
(`results/teacher_vllm_test.json`).

### Distillation comparison (first run, 2026-11-30)

`notebooks/07_compare.ipynb` trains `Qwen3.5-0.8B` four ways on the same 3,945
sentences and scores each on dev against human labels.

| Run | Target | Loss |
|---|---|---|
| `B` | Human answers | Cross-entropy |
| `C-text` | Teacher answers | Cross-entropy |
| `C-logit` | Teacher probabilities | `T^2 * KL(teacher, student)`, T = 2 |
| `C-combined` | Both | `0.5 * KL term + 0.5 * cross-entropy` |

- `scripts/prepare_distill.py` writes the two matched training files. The 55
  sentences without a usable teacher answer are left out of all four runs.
- The three teacher runs use the teacher's exact answer tokens.
- The teacher distribution is rebuilt from its top 50 tokens, so at T = 2 it is
  an approximation. 28 answers came from a sampled retry.
- The teacher saw extra tagging rules; the student gets the short prompt.
- Temperature and weight are starting values, to be tuned on dev only.
- The notebook first runs a preflight of all four methods (5 steps, 16 dev rows)
  and starts the full training only if it passes. Training logs loss, the KL and
  cross-entropy terms, learning rate, gradient norm, speed, time left and GPU
  memory, and saves them to `metrics.jsonl`.

#### Results on dev, one seed

4,066 dev rows against human labels (`results/comparison_dev_seed1.json`).

| Method | Intent correct | Full answer correct | Slot F1 | Intent macro-F1 | Usable | Arabic / English intent |
|---|---|---|---|---|---|---|
| **B: fine-tuning** | **77.6%** | **56.0%** | **0.703** | **0.768** | 98.1% | 71.0% / 84.2% |
| C-combined | 71.4% | 35.6% | 0.496 | 0.727 | 97.6% | 65.4% / 77.4% |
| C-logit | 71.2% | 35.8% | 0.497 | 0.733 | 96.8% | 64.5% / 77.9% |
| C-text | 71.1% | 35.5% | 0.496 | 0.714 | 97.8% | 64.8% / 77.4% |

- Fine-tuning is ahead of every distillation method by about 6 points on intents
  and 20 points on full answers. A bootstrap over dev rows gives 95% intervals of
  about 5 to 8 and 19 to 22 points.
- The three distillation methods differ by less than 0.4 points on intents and
  full answers; this run cannot separate them.
- Without the flagged Arabic rows: B 79.7% intents and 57.9% full answers; the
  distillation methods about 73.5% and 37%.
- Each run took about 104 minutes on one T4 with a peak of 7.6 GB. The four runs
  took 4 hours 2 minutes of Kaggle time on two T4s.
- Logit distillation also needs the saved probabilities (about 71 MB against
  10 MB of text answers).
- One seed and dev data only. These are not the final test results, and they
  apply to this teacher, student and task.

#### Final test results, one seed

5,948 test rows against human labels (`results/comparison_test_seed1.json`),
answered with vLLM by `notebooks/08_test.ipynb`.

| Method | Intent correct | Full answer correct | Slot F1 | Intent macro-F1 | Usable | Arabic / English intent |
|---|---|---|---|---|---|---|
| **B: fine-tuning** | **77.4%** | **56.8%** | **0.692** | **0.762** | 97.6% | 69.5% / 85.2% |
| C-logit | 69.6% | 36.0% | 0.476 | 0.712 | 97.0% | 62.8% / 76.3% |
| C-text | 69.5% | 35.2% | 0.474 | 0.697 | 98.1% | 63.8% / 75.3% |
| C-combined | 69.3% | 35.9% | 0.473 | 0.706 | 97.4% | 63.0% / 75.7% |

- Fine-tuning is ahead of every distillation method by about 8 points on intents
  and 21 points on full answers (95% bootstrap intervals over test rows: about 7
  to 9 and 20 to 22 points).
- The distillation methods are within 0.3 points on intents. C-logit is 0.9 points
  above C-text on full answers (interval 0.1 to 1.7); with one seed this is too
  small to count as a real advantage.
- Without the flagged Arabic rows: B 79.7% intents and 59.0% full answers; the
  distillation methods about 71.8% and 37%.
- Before testing, each model answered dev again with vLLM: 99.6% to 99.8% of
  answers were identical to transformers and scores differed by under 0.1 points.
- vLLM answered about 11 rows per second against 5.6 with transformers, but its
  10-minute first start made this small job slower overall.
- One seed only. The teacher, student and task limit how far this carries.

### Teacher dataset (built 2026-11-29)

`Qwen/Qwen3.5-9B` labeled the data with vLLM on two T4s
(`notebooks/06_teacher_dataset.ipynb`, `results/teacher_dataset.json`).

| Set | Rows | Usable | Intent correct | Full answer correct | Slot F1 |
|---|---|---|---|---|---|
| Confirmation (dev) | 100 | 99.0% | 82.0% | 45.0% | 0.512 |
| Training (`core_train`) | 4,000 | 98.6% | 77.7% | 42.6% | 0.514 |
| Teacher test | 1,000 | 99.4% | 74.5% | 38.9% | 0.486 |

The training dataset has 3,945 usable rows (1,997 English, 1,948 Arabic), all 60
intents, and the top 50 token probabilities at 80,406 answer positions. It stays
out of Git. The teacher test score is the unbiased one: the small check sets gave
higher figures.
