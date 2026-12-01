# Changelog

## Unreleased

### Added

- Project plan, research notes and milestones.
- MASSIVE English and Arabic data analysis, HTML report and cleaning.
- Preprocessing: prompts, targets, experiment subsets and token encoding.
- Tests, GitHub Actions CI, secret scan and Apache 2.0 license.
- Teacher labeling with answer checks and resume, plus teacher scoring.
- Teacher tagging rules and a second dev set to confirm them.
- Student evaluation, Kaggle bundle and the baseline notebook.
- Baseline results for the untrained student on the dev split.
- LoRA training, experiment runner and the fine-tuning notebook.
- Fine-tuning results for run B (3 seeds) on the dev split.
- GPU teacher labeling and a notebook comparing two open teacher models.
- GPU time, memory, power and token measurement for the comparison.
- Comparison results for Qwen3.5-4B and 9B.
- vLLM test results: speed, accuracy and saved probabilities.
- Changed the student to Qwen3.5-0.8B and the labeling teacher to Qwen3.5-9B.
- A short speed check notebook for the new student.
- Teacher dataset builder and labeling notebook with probability saving per chunk.
- Teacher-labeled training dataset: results recorded.
- Logit and combined distillation losses; fine-tuning and distillation share the same sentences.
- Notebook comparing fine-tuning with three distillation methods.
- Preflight gate and detailed training, runner, scoring and GPU logs.
- The bundle can be split into pieces for size-limited uploads; the notebook joins them.
- First comparison results: fine-tuning and three distillation methods on dev.
- Final test results, scored with vLLM after a check against the dev scores.
- A workflow that creates a GitHub release for a version tag.
- A 70/30 hybrid of fine-tuning and distillation, tested on images and speech.
- Experiment 3: speech to text on AMI, with fine-tuning and hybrid results on dev.
- Each experiment has its own README section and detail page, with new charts.
- Charts on every experiment page; the image chart marks the run that was not done.
- Experiment 2 in the main README, with an animated chart of the test results.
- Experiment 2: final test results for the teacher and all eight students.
- Experiment 2: a final test notebook that scores every model once.
- Experiment 2: a mixed-image run that reuses the teacher, with dev results.
- Experiment 2, with first dev results: fine-tuning vs distillation on CIFAR-10, with quality gates and a self-contained notebook.
- Animated flow diagrams for training, evaluation and CI/CD; chart bars animate continuously.
- Result charts and a results summary at the top of the README.
- Shorter README with installation, usage and reproduction steps; details moved to `docs/`.
- Animated charts, the model card and the scripts that summarize the dev and test results.
- The fine-tuned adapter is published on [Hugging Face](https://huggingface.co/bola23/Qwen3.5-0.8B-LoRA-Voice-Commands-EN-AR).
- vLLM labeler and a speed test, including two quantized larger models.
- Qwen3-8B test that saves top-50 token probabilities for logit distillation.
- The vLLM notebook links libcuda, which vLLM needs to compile kernels on Kaggle.

### Fixed

- Formatting no longer fails when a data subset is empty.
- The fine-tuning notebook removes Kaggle's old torchao, which stopped LoRA from loading.
- Training no longer runs out of GPU memory: the loss is computed only on answer tokens.
- Gradient checkpointing keeps a training batch within a T4's memory.
