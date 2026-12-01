# Hybrid fine-tuning and distillation (SFT + KD)

[← Back to the README](../README.md)

## The idea

Fine-tuning learns from human labels. Distillation learns from a teacher's
probabilities. The hybrid uses **both on every training example**; the data is not
split into hard and soft samples.

```text
total = w * SFT + (1 - w) * KD
SFT = cross-entropy(student, human label)
KD  = T^2 * KL(teacher probabilities at T, student probabilities at T)
```

The two are added before one backward pass. The tested weight is `w = 0.7`
(70% fine-tuning, 30% distillation). It is a setting, so other weights such as 0.3
or 0.5 can be run.

## Keeping teacher and student aligned

| Experiment | How the two losses line up |
|---|---|
| Images | Both look at the same picture. With mixed pictures, SFT mixes the two human labels by area and KD uses the teacher's output for that picture |
| Speech | The teacher reads the **same human transcript** as the student, so both losses sit on the same token positions. The teacher's 50 most likely tokens are saved per position |

## Settings

| | Images | Speech |
|---|---|---|
| Teacher → student | ConvNeXt-Tiny → MobileNetV3-Small 0.5 | Whisper `medium.en` → `tiny.en` |
| Temperature `T` | 4 | 2 |
| Training | 40 epochs on mixed pictures | 4 passes, 19,984 utterances |
| Code | `cifar10-distillation/cifar_hybrid.py` | `stt-distillation/stt_hybrid_run.py` |
| Notebook | `cifar10_hybrid.ipynb` | `stt_hybrid.ipynb` |

## Results

![Animated chart: on images the 70/30 hybrid led fine-tuning by 0.90 points on the test set](../results/charts/cifar_test_leads.svg)

![Animated bar chart of speech word error rates: fine-tuning 15.3%, 70/30 hybrid 16.5%, teacher 17.3%; lower is better](../results/charts/speech_dev.svg)

| Model | Images: test accuracy | Speech: dev word errors |
|---|---|---|
| Fine-tuning only | 92.61% | **15.32%** |
| **70/30 hybrid** | **93.51%** | 16.54% |
| Distillation only (best of three) | 93.45% | Not run |
| Teacher | 98.42% | 17.26% |

- Images: the hybrid beat fine-tuning by 0.90 points (95% interval 0.56 to 1.24).
  Its lead over the distilled students (0.06 to 0.25 points) includes zero.
- Speech: the hybrid made 1.22 points more word errors than fine-tuning (95%
  interval 0.76 to 1.70). The teacher there was weaker than the fine-tuned student.
- One training per model. Intervals come from drawing the scored examples again at
  random, so they do not show how much a second training would differ.
- The hybrid has not been run on the text experiment.
