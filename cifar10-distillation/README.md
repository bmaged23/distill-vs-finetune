# Experiment 2: fine-tuning vs distillation on images

[← Back to the project README](../README.md)

**Status:** dev results below (2026-11-30). The test images have not been scored.

The [first experiment](../README.md#results) used a large language model as the
teacher, and that teacher was no better than the fine-tuned student. This one
repeats the comparison with a small, specialised teacher that must first prove
it is clearly better than fine-tuning.

## Setup

| Part | Choice |
|---|---|
| Task | Recognise 10 kinds of objects in 32x32 pictures ([CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)) |
| Teacher | `convnext_tiny.fb_in22k_ft_in1k` (about 28 million parameters), fine-tuned on CIFAR-10 |
| Student | `mobilenetv3_small_050.lamb_in1k`, pretrained (about 0.6 million parameters with 10 classes) |
| Images | 45,000 for training, 5,000 for dev, 10,000 for the final test |
| Repeats | One training per method |

## Results on dev

5,000 images, one training per method (`results_dev.json`).

| Model | Dev accuracy | Parameters | File size | Training minutes | Peak GPU memory | ms per image |
|---|---|---|---|---|---|---|
| Teacher (ConvNeXt-Tiny) | 98.98% | 27.83 million | 111.4 MB | 20.6 | 8.8 GB | 5.8 |
| **B: fine-tuning** | 93.06% | 0.58 million | 2.4 MB | 6.4 | 1.8 GB | 5.3 |
| C-hard | 92.94% | 0.58 million | 2.4 MB | 6.4 | 1.8 GB | 5.6 |
| C-soft | 93.28% | 0.58 million | 2.4 MB | 6.3 | 1.8 GB | 5.5 |
| C-combined | 93.54% | 0.58 million | 2.4 MB | 6.7 | 1.8 GB | 5.4 |

- Both gates passed: the teacher leads fine-tuning by 5.9 points.
- The four students are within 0.6 points of each other. With one training each
  and 5,000 images, this does not show that distillation beats fine-tuning.
- The teacher agrees with the human labels on 99.92% of the training copies,
  so it tells the students almost nothing that the labels do not.
- The student is 48 times smaller than the teacher. Time per image is similar here
  because a single image on a GPU is dominated by overhead.
- Saved teacher outputs: 14.4 MB, made in 9.4 minutes.

## Runs

| Run | The student learns from |
|---|---|
| `B` | Fine-tuning on the human labels |
| `C-hard` | The teacher's chosen class |
| `C-soft` | The teacher's probabilities, `T^2 * KL(teacher, student)`, T = 4 |
| `C-combined` | `0.5 * soft + 0.5 * hard` |

- All four start from the same pretrained student and see the same images in the
  same order, with the same settings.
- The distilled runs do not use the human labels as training targets. Human
  labels are used to pick each run's best epoch on dev.
- Each training image has 8 fixed shifted or mirrored copies. The teacher's
  outputs for all of them are computed once and reused.

## Quality gates

1. The teacher must reach **97%** on dev.
2. The teacher must lead run `B` by at least **2 points** on dev.

If a gate fails, the run stops there.

## Run it

1. Create a Kaggle notebook from `cifar10_distillation.ipynb`.
2. Choose **GPU T4 x2**, turn **Internet on**, then **Save Version, Save & Run All**.
3. Download `cifar10_results.zip` from the output.

The notebook holds all the code and downloads the data and pretrained models.
After changing a file here, run `python3 build_notebook.py`.

## Limits

- One training per method, so small differences between methods will not be
  conclusive.
- The teacher is trained on the same images it then labels, so its probabilities
  may be very close to certain.
- CIFAR-10 states no license; its images are not stored in this repository.
- The teacher and student weights come from `timm` (Apache 2.0).
