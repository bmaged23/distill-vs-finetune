# Project plan

[← Back to the README](../README.md)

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
2026-11-28. The release workflow in `.github/workflows/release.yml` creates a
GitHub release for a version tag. It does not touch Hugging Face and has no
manual approval step yet; both are still *proposed* below. Training runs on
Kaggle, **not** in GitHub Actions.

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
| M11 | Automated releases | A version tag produces a release after approval | Release workflow added; first tag and approval step pending |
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
