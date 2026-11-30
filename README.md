# Distillation vs Fine-Tuning

**Does a small language model learn better from human labels (fine-tuning) or
from a large model's labels (distillation)?**

This project trains one small model both ways on English and Arabic
voice-assistant commands, compares the results on the same test set, and
publishes the better model to Hugging Face.

**Model:** [`bola23/Qwen3.5-0.8B-LoRA-Voice-Commands-EN-AR`](https://huggingface.co/bola23/Qwen3.5-0.8B-LoRA-Voice-Commands-EN-AR)
(fine-tuned LoRA adapter, public beta)

> 🚧 **Beta.** Each method was trained once, so treat the numbers as a first
> result. The project is for learning and research, not production use.

## Results

**Fine-tuning won.** On the 5,948-sentence test set it beat all three
distillation methods by about 8 points on intents and 21 points on full answers.

![Test results: fine-tuning 77.4% intent and 56.8% full answers; the three distillation methods about 69.5% and 36%](results/charts/test_scores.svg)

| Method | What the student learned from | Intent correct | Full answer correct | Slot F1 |
|---|---|---|---|---|
| **Fine-tuning** | Human labels | **77.4%** | **56.8%** | **0.692** |
| Text distillation | The teacher's answers | 69.5% | 35.2% | 0.474 |
| Logit distillation | The teacher's token probabilities | 69.6% | 36.0% | 0.476 |
| Combined distillation | Probabilities and answers | 69.3% | 35.9% | 0.473 |

All four trained `Qwen3.5-0.8B` on the same 3,945 English and Arabic sentences.
The teacher was `Qwen3.5-9B`.

- **Probabilities did not help here.** The three distillation methods are
  effectively tied.
- **The students share the teacher's mistakes.** On dev, 46% to 48% of their wrong
  intents are a confusion the teacher also made at least 3 times in training,
  against 21% for fine-tuning. The teacher matched the human labels on only 43%
  of full training answers. This is an association, not proof of the cause.
- **Arabic is harder** than English for every method.
- **Same training time and memory:** about 104 minutes and 7.6 GB on one T4 for
  each method. Logit distillation also stores the teacher's probabilities.
- **Limits:** one training run per method, one task, one teacher and one student.
  This does not show that fine-tuning is better in general.

![Test results by language: English is higher than Arabic for every method](results/charts/test_languages.svg)

Details: [final test results](#final-test-results-one-seed) and
[error analysis](docs/comparison-dev.md).

## Contents

- [Results](#results)
- [The task](#the-task)
- [How it works](#how-it-works)
- [Components](#components)
- [Models](#models)
- [Data](#data)
- [Preprocessing](#preprocessing)
- [Experiments](#experiments)
- [Evaluation](#evaluation)
- [Where things run](#where-things-run)
- [Publishing to Hugging Face](#publishing-to-hugging-face)
- [CI/CD with GitHub Actions](#cicd-with-github-actions)
- [Docker](#docker)
- [Milestones](#milestones)
- [Risks and limits](#risks-and-limits)
- [Getting started](#getting-started)
- [Credits and licenses](#credits-and-licenses)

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

## How it works

```mermaid
flowchart LR
    raw[MASSIVE<br/>English + Arabic] --> clean[Clean and split]
    clean --> human[Human labels]
    clean --> teacher[Teacher labels<br/>Qwen3.5-9B]
    human --> ft[Fine-tuned student]
    teacher --> kd[Distilled student]
    ft --> pick[Choose on dev set]
    kd --> pick
    pick --> test[Score on test set]
    pick --> hf[Hugging Face]
```

## Components

| Component | File or folder | What it does | State |
|---|---|---|---|
| Model settings | `configs/models.yaml` | Names the student and teacher | Done |
| Data analysis | `scripts/analyze_massive.py` | Computes statistics and samples | Done |
| Data report | `scripts/build_data_report.py` | Builds the HTML report | Done |
| Data cleaning | `scripts/prepare_data.py` | Cleans and checks train, dev and test | Done |
| Example formatting | `scripts/format_examples.py` | Builds prompts, targets and subsets | Done |
| Token encoding | `scripts/encoding.py` | Masks the prompt and pads batches | Done |
| Token check | `scripts/check_tokens.py` | Checks encoding with the real tokenizer | Done |
| Teacher client | `scripts/teacher.py` | Builds requests, checks answers, handles limits | Done |
| Teacher labeling | `scripts/label_with_teacher.py` | Calls the teacher and resumes | Done |
| Teacher rules | `configs/teacher_guide.txt` | Tagging rules for the teacher only | Done |
| Teacher scoring | `scripts/score_teacher.py` | Compares with human labels, measures tokens | Done |
| Scores | `scripts/scoring.py` | Metrics shared with the evaluation | Done |
| Training | `scripts/train.py` | LoRA training of one run | Done |
| Experiment runner | `scripts/run_experiments.py` | Trains and scores runs, one per GPU, and resumes | Done |
| Training settings | `configs/training.json` | Settings shared by all trained runs | Done |
| Evaluation | `scripts/evaluate.py` | Scores every student run the same way | Done |
| Kaggle bundle | `scripts/make_kaggle_bundle.py` | Packs code and data for upload | Done |
| Teacher dataset | `scripts/label_vllm.py`, `scripts/build_distill_dataset.py` | Labels on Kaggle with vLLM | Done |
| Final test | `scripts/merge_adapter.py`, `scripts/evaluate_vllm.py` | Scores merged models with vLLM | Done |
| Error analysis | `scripts/analyze_comparison.py` | Compares the methods' mistakes | Done |
| Charts | `scripts/make_charts.py` | Draws the result charts | Done |
| Model publishing | `scripts/publish_model.py` | Automated model upload (done by hand for now) | Planned |
| Notebooks | `notebooks/` | Run training and evaluation on Kaggle | Done for A to C |
| Tests | `tests/` | Checks the code on small made-up examples | Done |
| Automation | `.github/workflows/` | CI and releases | CI done; releases planned |
| Results | `results/` | Reports, metrics and charts | Done for A to C |
| Research notes | `docs/task-research.md` | Why tasks were compared | Done |

## Models

| Role | Model | License | Runs on |
|---|---|---|---|
| Student | [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B) | Apache 2.0 | Kaggle GPU (T4) |
| Teacher | [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) | Apache 2.0 | Kaggle, two T4s, vLLM |

- Both are Qwen3.5 models with the same tokenizer. Only their text part is used.
- The student has 24 layers; 18 use linear attention. A 60-step check on one T4
  measured about 8.9 seconds per step (about 1.9 hours per seed for run B) with
  7.4 GB peak memory, using the slower reference kernels
  (`results/speed_check_qwen3.5-0.8b.json`).
- The teacher was chosen on 100 dev sentences (84% intents correct with vLLM).
  `openai/gpt-oss-120b` on Groq was used for the first teacher check (87%).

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

Runs B and C are measured: see [Results](#results). Runs D and E are future work.

## Where things run

| Work | Where |
|---|---|
| Data cleaning and formatting | Local machine |
| Teacher labeling | Kaggle with vLLM (first checks used Groq) |
| Training and evaluation | **Kaggle** |

### Kaggle

- Accelerator: GPU T4 x2. Training uses one T4 so runs are easy to compare.
- Limits reported by third-party sources (check your account): about 30 GPU
  hours a week and 12 hours per session. Phone verification is required.
- Use fp16 mixed precision, because the T4 has no native bf16.
- Turn on Internet in the notebook settings.
- Keep formatted data, teacher labels and trained adapters in private Kaggle
  datasets or notebook output.
- For uploading models, store `HF_TOKEN` under **Add-ons > Secrets**.

At first, notebooks are uploaded by hand. The teacher key (`GROQ_API_KEY`)
stays in the local `.env`.

### Baseline run

1. Build the bundle: `python3 scripts/make_kaggle_bundle.py`. It packs only the
   listed scripts and data into `dist/kaggle_bundle.zip`.
2. On Kaggle, create a **private** dataset from that zip.
3. Import `notebooks/01_baseline.ipynb`, add the dataset, choose **GPU T4 x2**,
   turn Internet on and run all cells.
4. Download `baseline_dev.json` and `baseline_dev_predictions.jsonl` into
   `results/` and `data/predictions/`.

### Time estimate for teacher labels

Measured on 2026-11-28 with the final rules and 10 sentences per request: about
120 counted tokens per label, assuming cached tokens do not count against the
limit, as Groq's documentation states. At 200,000 tokens a day that is about
1,700 labels a day, or 5 to 6 days for 9,000 labels. If cached tokens counted,
it would take about twice as long. Check your account's limits.

### Fine-tuning run

1. Build the bundle (`python3 scripts/make_kaggle_bundle.py`) and upload it as a
   **new version** of the private Kaggle dataset.
2. Import `notebooks/02_finetune.ipynb`, add the dataset, choose **GPU T4 x2**
   and turn Internet on.
3. Choose **Save Version, Save & Run All**, so the run continues without the
   browser. A quick check runs first, then run B with 3 seeds, two at a time.
4. Download `m6_results.zip` from that version's output.

Run E is much longer and needs its own version that fits Kaggle's session limit.

## Publishing to Hugging Face

**Published 2026-11-30:** [`bola23/Qwen3.5-0.8B-LoRA-Voice-Commands-EN-AR`](https://huggingface.co/bola23/Qwen3.5-0.8B-LoRA-Voice-Commands-EN-AR),
public. It holds the fine-tuned LoRA adapter (run B, seed 1), its settings, the
system prompt and a model card. Unlike the plan below, it was made public
directly and no merged model was uploaded. On the same day
`notebooks/09_model_check.ipynb` ran the model card's example on a Kaggle T4
after removing Kaggle's `torchao` package: it passed, and 20 of 20 dev commands
matched the answers saved during evaluation.

The winner was clear on both dev and test, so run B was published. Still to do:
a merged model that loads without `peft`, and an automated, approved upload.

## CI/CD with GitHub Actions

The CI workflow is in `.github/workflows/ci.yml` and first passed on GitHub on
2026-11-28. Releases are planned. Training runs on Kaggle, **not** in GitHub Actions.

### CI: on every push and pull request

| Check | Purpose |
|---|---|
| Lint and format (Ruff) | Keep the code clean |
| Unit tests (pytest) | Cleaning, formatting, encoding, answer checks and scoring |
| Smoke test | Run the data pipeline on a small made-up sample |
| Config check | Settings files load and are complete |
| Secret scan | Stop keys from being committed |

CI needs no GPU, API key, model download or full dataset.

### CD: on a version tag such as `v1.0.0`

```mermaid
flowchart LR
    tag[Version tag] --> tests[Run CI] --> approve[Manual approval]
    approve --> release[GitHub release]
    approve --> hf[Update model card and<br/>tag on Hugging Face]
```

- Model weights go from Kaggle to the private Hugging Face repository. They are
  never stored in Git.
- The release job updates the model card and version tag there, after a manual
  approval in a protected GitHub environment.
- Making the model public stays a manual step.
- `HF_TOKEN` is stored as a GitHub environment secret.

## Docker

**Not decided. Recommendation: skip it for now.**

| Need | Docker required? |
|---|---|
| Training | No, it runs on Kaggle |
| Sharing the model | No, Hugging Face does this |
| Running the tests in CI | No |
| Offering the model as a local web service or API | Useful |

Revisit after the results. If we build a demo API, add a `Dockerfile`, a compose
file, an image build in CI and a push to Docker Hub on release. A hosted demo on
Hugging Face Spaces is another option.

## Milestones

| # | Milestone | Done when | State |
|---|---|---|---|
| M0 | Plan and choices | Models, dataset, languages and compute are chosen | Done |
| M1 | Data analysis and cleaning | Report built and cleaning checks pass | Done |
| M2 | Preprocessing | Prompts, targets and subsets are built and tested | Done |
| M3 | Repository and CI | GitHub repository exists and CI passes | Done |
| M4 | Teacher check | 100 sentences scored and prompt fixed | Done |
| M5 | Baseline | Untrained student scored on dev | Done for `Qwen3-0.6B`; to repeat for `Qwen3.5-0.8B` |
| M6 | **Fine-tuning** | B trained with human labels | Done, 1 seed |
| M7 | Teacher labeling | Labels for C saved and checked | Done |
| M8 | **Distillation** | C trained with teacher labels | Done, 1 seed, three methods |
| M9 | **Comparison** | Results table, charts and error analysis | Done |
| M10 | Model release | The winner verified and published on Hugging Face | Done |
| M11 | Automated releases | A version tag produces a release after approval | Planned |
| M12 | Presentation | Final README, Docker decision, optional demo and LinkedIn post | In progress |

There is no deadline.

### Future work

- Two more seeds for B and C, to report the spread between runs.
- Run D (more teacher-labeled data) and run E (all human-labeled data).
- Better teacher labels or distillation settings, tuned on dev only.
- A baseline for the untrained `Qwen3.5-0.8B`.

## Risks and limits

| Risk | How we handle it |
|---|---|
| The teacher labels badly, especially in Arabic | Test 100 sentences before labeling more |
| The student copies teacher mistakes | Report teacher label accuracy beside results |
| The student is too weak | Check early training on dev; the student was changed to `Qwen3.5-0.8B` |
| Fp16 training is unstable | Check the loss early and fall back to full precision |
| API limits or model availability change | Save progress; the teacher is configurable |
| Rare intents have very few examples | Report macro-F1 and note untested intents |
| Cleaning choices affect results | Rules are documented and removed rows are saved |
| The teacher may already know this public dataset | State this when reporting teacher results |

Results will apply to this task, these two languages and these two models. They
will not show that one method is better in general.

## Getting started

To use the trained model, follow the example on its
[Hugging Face page](https://huggingface.co/bola23/Qwen3.5-0.8B-LoRA-Voice-Commands-EN-AR).

The data steps, tests and charts run locally with Python 3 and
[uv](https://docs.astral.sh/uv/); training and scoring run on Kaggle. Run these
from the project folder.

```bash
mkdir -p data/download data/massive results
curl -fLo data/download/massive-1.1.tar.gz \
  https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz
tar -xzf data/download/massive-1.1.tar.gz -C data/massive \
  1.1/data/en-US.jsonl 1.1/data/ar-SA.jsonl

# Analyse, build the HTML report, then clean
python3 -I scripts/analyze_massive.py data/massive/1.1/data results/massive_stats.json
python3 -I scripts/build_data_report.py data/massive/1.1/data results/massive_stats.json results/massive_report.html
python3 -I scripts/prepare_data.py data/massive/1.1/data data/processed results/cleaning_summary.json

# Format examples, test, and check them with the Qwen3 tokenizer
python3 -I scripts/format_examples.py data/processed data/formatted results/formatting_summary.json
uv run --no-project --python 3.12 --with pytest==9.2.0 --with pyyaml==6.0.4 python -m pytest -q
uv run --no-project --python 3.12 --with transformers --with jinja2 \
  python scripts/check_tokens.py data/formatted results/token_report.json

# Redraw the result charts
python3 scripts/make_charts.py
```

**Keys:** for local runs, copy `.env.example` to `.env` and add them there.
Never put a key in a notebook or commit `.env`.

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

### Teacher check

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

### Layout

```text
configs/    model and experiment settings
data/       datasets and teacher labels (not committed)
docs/       research notes
notebooks/  Kaggle notebooks
results/    reports, metrics and charts
scripts/    project code
tests/      tests
```

## Credits and licenses

- **MASSIVE 1.1**, Amazon, CC BY 4.0:
  [repository](https://github.com/alexa/massive),
  [paper](https://arxiv.org/abs/2204.08582).
- **SLURP**, the source of the English sentences, CC BY 4.0:
  [repository](https://github.com/pswietojanski/slurp),
  [paper](https://aclanthology.org/2020.emnlp-main.588/).
- The reports in `results/` contain dataset samples under the same license, and
  the cleaned data is a modified version of MASSIVE.
- This project's code is licensed under [Apache 2.0](LICENSE). See also
  [CONTRIBUTING](CONTRIBUTING.md), [SECURITY](SECURITY.md) and the
  [changelog](CHANGELOG.md).

Author: Bola Maged
