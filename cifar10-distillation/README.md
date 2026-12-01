# Experiment 2: fine-tuning vs distillation on images

[← Back to the project README](../README.md)

**Status:** finished; final test results below (2026-11-30).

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

## Final test results

![Animated chart: with mixed images the distilled students and the 70/30 hybrid led fine-tuning by 0.65 to 0.90 points, all with intervals above zero; without mixing the leads were 0.16 to 0.33 points with intervals that include zero; the hybrid was not run without mixing](../results/charts/cifar_test_leads.svg)

10,000 images, each model scored once (`results_test.json`). The teacher scored
**98.42%**. In brackets: the lead over that run's fine-tuning in points, with a
95% interval from drawing the test images again at random.

| Student (0.58 million parameters) | First run | Mixed images |
|---|---|---|
| **B: fine-tuning** | 92.42% | 92.61% |
| C-hard | 92.62% (+0.20; -0.05 to +0.46) | 93.45% (+0.84; +0.42 to +1.22) |
| C-soft | 92.58% (+0.16; -0.23 to +0.57) | 93.26% (+0.65; +0.27 to +1.04) |
| C-combined | 92.75% (+0.33; -0.06 to +0.72) | 93.31% (+0.70; +0.28 to +1.10) |

- **With mixed images, every distilled student beat fine-tuning**, by 0.65 to 0.84
  points, and all three intervals are above zero.
- Without mixing, the leads were 0.16 to 0.33 points and every interval includes
  zero: this test does not separate them.
- The intervals cover only which images were tested. Each model was trained once,
  so they do not show how much a second training would differ.
- Copying the teacher's chosen class (`C-hard`) did as well as using its
  probabilities.
- The mixed run trained longer, so compare students within a column. The patch
  placement noted above may favor distillation in the mixed run.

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

## Second run: mixed images

Because the teacher agreed with the labels on almost every training copy, a
second run (`config_mixed.json`, `cifar10_mixed.ipynb`) trains all four students
on **mixed pictures**: half are blended with another picture (mixup), half get a
square patch of it (CutMix). Fine-tuning mixes the two human labels in the same
proportion; distillation uses the teacher's answer for the mixed picture. It uses
10 fixed mixed copies and 40 epochs, and reuses the trained teacher. Its notebook
needs the output of the first run as input. Compare its students with each other,
not with the first run, which trained for fewer epochs.

### Results on dev

Teacher 98.98% (reused). One training per method (`results_mixed_dev.json`).

| Student | Best dev accuracy | Mean of the last 5 epochs | Training minutes |
|---|---|---|---|
| **B: fine-tuning** | 93.62% | 93.46% | 10.6 |
| C-hard | 94.24% | 94.18% | 10.6 |
| C-soft | 93.96% | 93.89% | 10.6 |
| C-combined | 94.20% | 94.12% | 10.9 |

- All three distilled students are above fine-tuning, by 0.34 to 0.62 points on the
  best epoch. With one training each and 5,000 images this is a small difference
  that could still be chance.
- On mixed pictures the teacher names the picture's own class 45% of the time and
  the class with the larger share 84% of the time. Classes here are taken from the
  first run's teacher answers, which match the labels on 99.9% of copies.
- Blended pictures follow the shares closely. In patched pictures the teacher
  favors the patch's class: with about equal areas it names it 77% of the time.
  The patch is kept inside the picture, so it often covers the middle. Fine-tuning
  gets area-based labels, which fit these pictures less well; this may favor
  distillation in this comparison.

## Final test

`cifar10_test.ipynb` scores the teacher and the students of both runs once on the
10,000 test images. It needs the outputs of both training notebooks as inputs.
Each model must first reproduce its dev accuracy.

## Hybrid fine-tuning and distillation (`cifar10_hybrid.ipynb`)

One more student with mixed images and **both losses on every picture**:
`total = 0.7 * SFT (human labels) + 0.3 * KD (teacher probabilities, times T^2)`.
It reuses the mixed run's teacher outputs and compares with that run's students.

| Student (mixed images) | Dev accuracy | Test accuracy | H-70's test lead in points (95% interval) |
|---|---|---|---|
| **H-70: 70% SFT + 30% KD** | **94.58%** | **93.51%** | - |
| B: fine-tuning | 93.62% | 92.61% | +0.90 (+0.56 to +1.24) |
| C-hard | 94.24% | 93.45% | +0.06 (-0.27 to +0.39) |
| C-soft | 93.96% | 93.26% | +0.25 (-0.05 to +0.56) |
| C-combined | 94.20% | 93.31% | +0.20 (-0.10 to +0.49) |

H-70 clearly beat fine-tuning on test. Its leads over the distilled students are
small and their intervals include zero. One training per model; the weighting was
tested once, after the other test results were known, and was not tuned on them.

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
