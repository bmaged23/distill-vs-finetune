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

### Fixed

- Formatting no longer fails when a data subset is empty.
- The fine-tuning notebook removes Kaggle's old torchao, which stopped LoRA from loading.
- Training no longer runs out of GPU memory: the loss is computed only on answer tokens.
- Gradient checkpointing keeps a training batch within a T4's memory.
