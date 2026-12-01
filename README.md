# Distillation vs Fine-Tuning

[![CI](https://github.com/bmaged23/distill-vs-finetune/actions/workflows/ci.yml/badge.svg)](https://github.com/bmaged23/distill-vs-finetune/actions/workflows/ci.yml)
[![Model on Hugging Face](https://img.shields.io/badge/Hugging%20Face-model-yellow)](https://huggingface.co/bola23/Qwen3.5-0.8B-LoRA-Voice-Commands-EN-AR)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

**Does a small model learn better from human labels (fine-tuning), from a larger
model's answers (distillation), or from both together (hybrid)?**

Three experiments test this on different kinds of data. Each model was trained
once.

## Results

| Experiment | Task | Teacher → student | Best method | 70/30 hybrid vs fine-tuning |
|---|---|---|---|---|
| [1. Language](#experiment-1-voice-commands) | Voice commands as text, **English and Arabic** | `Qwen3.5-9B` → `Qwen3.5-0.8B` | **Fine-tuning** (77.4% intent on test) | Not run |
| [2. Images](#experiment-2-images) | 10 kinds of objects (CIFAR-10) | ConvNeXt-Tiny → MobileNetV3-Small 0.5 | **70/30 hybrid** (93.51% on test, tied with distillation) | **Better** by 0.90 points |
| [3. Speech](#experiment-3-speech-to-text) | English meeting speech to text (AMI) | Whisper `medium.en` → `tiny.en` | **Fine-tuning** (15.32% word errors on dev) | Worse by 1.22 points |

**The pattern:** methods that learn from the teacher helped only where the
teacher was much stronger than the fine-tuned student (images). See
[what the experiments suggest](#what-the-experiments-suggest).

## Contents

- [Results](#results)
- [Experiment 1: voice commands](#experiment-1-voice-commands)
- [Experiment 2: images](#experiment-2-images)
- [Experiment 3: speech to text](#experiment-3-speech-to-text)
- [The 70/30 hybrid method](#the-7030-hybrid-method)
- [What the experiments suggest](#what-the-experiments-suggest)
- [How it works](#how-it-works)
- [Use the model](#use-the-model)
- [Installation](#installation)
- [Reproduce the project](#reproduce-the-project)
- [Project structure](#project-structure)
- [CI/CD](#cicd)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Documentation](#documentation)
- [License and credits](#license-and-credits)

## Experiment 1: voice commands

**🏆 Fine-tuning won: 77.4% vs 69.6% on intent, 56.8% vs 36.0% on full answers**

Best distillation score shown for each. Test set: 5,948 unseen sentences, scored
against human labels.
**[Try the winning model on Hugging Face →](https://huggingface.co/bola23/Qwen3.5-0.8B-LoRA-Voice-Commands-EN-AR)**

```text
Input:  wake me up at seven am
Output: {"intent":"alarm_set","slots":[{"name":"time","value":"seven am"}]}
```

![Animated bar chart: fine-tuning reaches 77.4% correct intents and 56.8% fully correct answers; the three distillation methods about 69.5% and 36%](results/charts/test_scores.svg)

| Method | What the student learned from | Intent correct | Full answer correct | Slot F1 |
|---|---|---|---|---|
| **Fine-tuning** | Human labels | **77.4%** | **56.8%** | **0.692** |
| Text distillation | The teacher's answers | 69.5% | 35.2% | 0.474 |
| Logit distillation | The teacher's token probabilities | 69.6% | 36.0% | 0.476 |
| Combined distillation | Probabilities and answers | 69.3% | 35.9% | 0.473 |

- **Fine-tuning leads** by about 8 points on intents and 21 on full answers.
- **Probabilities did not help here:** the three distillation methods are
  effectively tied.
- **The students share the teacher's mistakes.** On the development set, 46% to
  48% of their wrong intents were a confusion the teacher also made at least 3
  times in training, against 21% for fine-tuning. This is an association, not
  proof of the cause.
- **Same training cost:** about 104 minutes and 7.6 GB on one T4 for each method.

![Animated bar chart: every method scores higher in English than in Arabic](results/charts/test_languages.svg)

Details: [experiments and results](docs/experiments.md) ·
[error analysis](docs/comparison-dev.md) · [model card](docs/model-card.md)

## Experiment 2: images

**The 70/30 hybrid and distillation beat fine-tuning when trained with mixed images**

A small, strong teacher (ConvNeXt-Tiny, **98.42%** on test) and a student **48
times smaller** (MobileNetV3-Small 0.5, pretrained). Test set: 10,000 images.

![Animated chart: with mixed images the distilled students and the 70/30 hybrid led fine-tuning by 0.65 to 0.90 points, all with intervals above zero; without mixing the leads were 0.16 to 0.33 points with intervals that include zero](results/charts/cifar_test_leads.svg)

| Student | First run | Mixed images |
|---|---|---|
| **Fine-tuning** | 92.42% | 92.61% |
| Distillation: teacher's chosen class | 92.62% | 93.45% |
| Distillation: teacher's probabilities | 92.58% | 93.26% |
| Distillation: both combined | 92.75% | 93.31% |
| **70/30 hybrid** (labels and probabilities) | Not run | **93.51%** |

- **Without mixing, no clear winner.** The teacher agreed with the labels on 99.9%
  of the training pictures, so it had little to add.
- **With mixed pictures** (blended or patched) the teacher's answers described what
  is visible, and every method using the teacher beat fine-tuning.
- **The hybrid was highest, but only just:** its leads over the distilled students
  (0.06 to 0.25 points) could be zero.
- **Read with care:** one training per model; the patch placement may favor the
  teacher-based methods; the mixed run also trained longer; the hybrid was tested
  after the other test scores were known.

Details and how to run it: [experiment 2](cifar10-distillation/README.md)

## Experiment 3: speech to text

**🏆 Fine-tuning won: 15.32% word errors, against 16.54% for the 70/30 hybrid**

Teacher Whisper `medium.en`, student `tiny.en` (20 times smaller), trained on
19,984 utterances from AMI meeting recordings. Scores are on 2,000 **dev**
utterances; the test split has not been used.

![Animated bar chart of word error rates: fine-tuning 15.3%, 70/30 hybrid 16.5%, teacher 17.3%; lower is better](results/charts/speech_dev.svg)

| Model | Word error rate (lower is better) |
|---|---|
| **Fine-tuning** | **15.32%** |
| 70/30 hybrid | 16.54% |
| Teacher, not trained on this data | 17.26% |
| Student before training (speed check, a different sample) | 23.4% |

- **Fine-tuning made the small model better than its teacher**, which is 20 times
  larger.
- **The hybrid did worse than fine-tuning** by 1.22 points (95% interval 0.76 to
  1.70). A weaker teacher is a likely reason, not a proven one.
- **Distillation alone was not run:** the first run stopped when the teacher
  failed to beat fine-tuning.

Details and how to run it: [experiment 3](stt-distillation/README.md)

## The 70/30 hybrid method

Every training example uses both losses, added before one backward pass:

```text
total = 0.7 * SFT (human labels) + 0.3 * KD (teacher probabilities, times T^2)
```

| Where | Fine-tuning | 70/30 hybrid | Teacher |
|---|---|---|---|
| Images (test accuracy) | 92.61% | **93.51%** | 98.42% |
| Speech (dev word errors) | **15.32%** | 16.54% | 17.26% |

How it is built and aligned: [hybrid method](docs/hybrid-sft-kd.md)

## What the experiments suggest

| Experiment | Teacher compared with fine-tuning | Did learning from the teacher help? |
|---|---|---|
| 1. Language | Weaker | No |
| 2. Images | Much stronger | Yes, slightly, with mixed images |
| 3. Speech | Weaker | No (hybrid) |

Check that the teacher is clearly better than fine-tuning before distilling. The
experiments differ in task, models and data, and each model was trained once, so
this is a likely reading, not a proven cause.

## How it works

Experiment 1. For the others see [images](cifar10-distillation/README.md) and
[speech](stt-distillation/README.md).

![Animated training flow: the same 3,945 sentences train one student with human labels (fine-tuning) and three students from the Qwen3.5-9B teacher (text, logit and combined distillation)](docs/assets/training-flow.svg)

![Animated evaluation flow: dev set, vLLM check, test set, then the winner is published](docs/assets/evaluation-flow.svg)

| Part | Choice |
|---|---|
| Student | [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B) with LoRA (rank 16) |
| Teacher | [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B), run with vLLM |
| Data | [MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive): 60 intents, 55 slot names |
| Training data | The same 3,945 sentences for all four methods |
| Compute | Kaggle, two T4 GPUs |

## Use the model

You need Python and an NVIDIA GPU. These library versions were used for
training, and the example below was run on a Kaggle T4. A fresh installation on
another machine has not been tested.

**1. Install**

```bash
pip install torch==2.11.0 transformers==5.20.2 peft==0.21.2 huggingface_hub
```

On Kaggle, the libraries are already there; first run
`pip uninstall -y torchao`.

**2. Run**

```python
import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

repo = "bola23/Qwen3.5-0.8B-LoRA-Voice-Commands-EN-AR"
base = "Qwen/Qwen3.5-0.8B"
tokenizer = AutoTokenizer.from_pretrained(base)
model = AutoModelForImageTextToText.from_pretrained(base)
model = PeftModel.from_pretrained(model, repo).merge_and_unload().to("cuda", torch.float16).eval()

system = open(hf_hub_download(repo, "system_prompt.txt"), encoding="utf-8").read()
messages = [{"role": "system", "content": system}, {"role": "user", "content": "wake me up at seven am"}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda")
output = model.generate(
    **inputs, max_new_tokens=160, do_sample=False, eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>")
)
print(tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True))
```

Change the command in `messages` to try your own, in English or Arabic. See the
[model card](docs/model-card.md) for details.

## Installation

For the data steps, tests and charts. You need Git, Python 3.11 or newer and
[uv](https://docs.astral.sh/uv/). No GPU or API key is needed.

```bash
git clone https://github.com/bmaged23/distill-vs-finetune.git
cd distill-vs-finetune

# Check that everything works
uv run --no-project --python 3.12 --with pytest==9.2.0 --with pyyaml==6.0.4 python -m pytest -q

# Redraw the result charts and flow diagrams
python3 scripts/make_charts.py
python3 scripts/make_diagrams.py
```

## Reproduce the project

Run the commands from the project folder.

**Step 1: get and prepare the data** (on your computer)

```bash
mkdir -p data/download data/massive
curl -fLo data/download/massive-1.1.tar.gz \
  https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz
tar -xzf data/download/massive-1.1.tar.gz -C data/massive \
  1.1/data/en-US.jsonl 1.1/data/ar-SA.jsonl

python3 scripts/analyze_massive.py data/massive/1.1/data results/massive_stats.json
python3 scripts/build_data_report.py data/massive/1.1/data results/massive_stats.json results/massive_report.html
python3 scripts/prepare_data.py data/massive/1.1/data data/processed results/cleaning_summary.json
python3 scripts/format_examples.py data/processed data/formatted results/formatting_summary.json
```

**Step 2: pack the code and data for Kaggle**

```bash
python3 scripts/make_kaggle_bundle.py
```

Upload `dist/kaggle_bundle.zip` as a **private** Kaggle dataset.

**Step 3: label the data with the teacher** (Kaggle, GPU T4 x2)

Run `notebooks/06_teacher_dataset.ipynb` and download `teacher_dataset.zip`.
Then make the matched training files and pack them:

```bash
python3 scripts/prepare_distill.py teacher_dataset.zip data/formatted
python3 scripts/make_kaggle_bundle.py
```

Upload the new zip as a new version of the dataset.

**Step 4: train and score** (Kaggle, GPU T4 x2, Internet on, *Save & Run All*)

| Notebook | What it does | Measured time |
|---|---|---|
| `07_compare.ipynb` | Trains the four methods and scores them on dev | About 4 hours |
| `08_test.ipynb` | Final test scores with vLLM | About 1 hour |
| `09_model_check.ipynb` | Checks the published model | A few minutes |

`08_test.ipynb` also needs the output of your step 07 notebook as an input.

**Step 5: analyse** (on your computer, using the downloaded result files)

```bash
python3 scripts/summarize_dev.py m8_results.zip results/comparison_dev_seed1.json
python3 scripts/summarize_test.py m9_test_results.zip m8_results.zip results/comparison_test_seed1.json
python3 scripts/analyze_comparison.py m8_results.zip teacher_dataset.zip data/formatted \
  results/comparison_analysis_seed1.json
```

Notebooks `01` to `05` are the earlier baseline, first fine-tuning run, teacher
comparison and speed tests. More detail: [running on Kaggle](docs/kaggle.md).

## Project structure

```text
cifar10-distillation/  experiment 2: code, notebooks and results
stt-distillation/      experiment 3: code, notebooks and results
configs/     model and training settings, teacher rules
data/        datasets and teacher answers (not committed)
docs/        detailed documentation
notebooks/   Kaggle notebooks
results/     reports, metrics and charts
scripts/     data, labeling, training, evaluation and analysis code
tests/       tests that need no GPU, key or dataset
.github/     CI workflow and dependency updates
```

Datasets, teacher answers, predictions and Kaggle result files are not stored in
Git. The trained adapter is on Hugging Face.

## CI/CD

![Animated CI/CD flow: lint, tests and a secret scan on every change; version tags create a release](docs/assets/ci-cd-flow.svg)

**Continuous integration** runs on every push and pull request
([workflow](.github/workflows/ci.yml)):

| Job | Checks |
|---|---|
| Lint and test | Ruff lint and format, then the pytest suite |
| Secret scan | Gitleaks over the whole Git history |

**Releases:** pushing a version tag such as `v1.0.0` on the main branch runs the
same checks and then creates a GitHub release
([workflow](.github/workflows/release.yml)):

```bash
git tag v1.0.0
git push origin v1.0.0
```

Model uploads to Hugging Face are done by hand.

## Limitations

- Each method was trained **once**, with one teacher and one student per task.
  This does not show that any method is better in general.
- Experiment 3 is scored on dev data only, and has no distillation-only run.
- The next points describe the language model of experiment 1.
- More than 2 in 10 intents and about 4 in 10 full answers of the best model are
  wrong. It is for learning and research.
- Arabic is clearly weaker than English.
- It reads text, not audio, and knows only the listed intents and slots.
- The teacher was given extra tagging rules, written with examples from human
  labels.

## Roadmap

| Done | Next |
|---|---|
| Data analysis, cleaning and formatting | Two more training seeds |
| Teacher selection and labeled dataset | More training data (runs D and E) |
| Fine-tuning and three distillation methods | A baseline for the untrained new student |
| Final test, error analysis and charts | Better distillation, tuned on dev only |
| Model published and checked | Automated model uploads |

## Documentation

| Document | Contents |
|---|---|
| [Experiment 2: images](cifar10-distillation/README.md) | Setup, quality gates, results and notebooks |
| [Experiment 3: speech](stt-distillation/README.md) | Setup, checks, results and notebooks |
| [Hybrid method](docs/hybrid-sft-kd.md) | The 70/30 loss, alignment and results |
| [Data and preprocessing](docs/data.md) | The task, dataset, cleaning, formatting and teacher labels |
| [Experiments and results](docs/experiments.md) | Runs, metrics and every measured result |
| [Error analysis](docs/comparison-dev.md) | Why distillation trailed |
| [Model card](docs/model-card.md) | Using the model, training settings and limits |
| [Running on Kaggle](docs/kaggle.md) | Notebooks and Kaggle settings |
| [Project plan](docs/project-plan.md) | Components, publishing, CI/CD, milestones and risks |
| [Data report](results/massive_report.html) | Interactive report; download it and open it in a browser |
| [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) | Project housekeeping |

## License and credits

- Code: [Apache 2.0](LICENSE).
- **MASSIVE 1.1**, Amazon, CC BY 4.0:
  [repository](https://github.com/alexa/massive),
  [paper](https://arxiv.org/abs/2204.08582).
- **SLURP**, the source of the English sentences, CC BY 4.0:
  [repository](https://github.com/pswietojanski/slurp),
  [paper](https://aclanthology.org/2020.emnlp-main.588/).
- The reports in `results/` contain dataset samples under the same license, and
  the cleaned data is a modified version of MASSIVE.
- **Qwen3.5** models by the Qwen team, Apache 2.0.
- **CIFAR-10** by Krizhevsky, Nair and Hinton ([page](https://www.cs.toronto.edu/~kriz/cifar.html)); it states no license
  and its images are not stored here.
- **ConvNeXt-Tiny** and **MobileNetV3** weights from `timm`, Apache 2.0.
- **AMI Meeting Corpus** ([dataset](https://huggingface.co/datasets/edinburghcstr/ami)), CC BY 4.0; its audio is not
  stored here.
- **Whisper** models by OpenAI, Apache 2.0.

**Author:** Bola Maged
