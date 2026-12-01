# Experiment 3: fine-tuning vs distillation for speech to text

[← Back to the project README](../README.md)

**Status:** fine-tuning and the 70/30 hybrid are measured on dev. Distillation
alone has not been run, and the test split has not been used.

![Word error rates on dev: fine-tuning 15.3%, 70/30 hybrid 16.5%, teacher 17.3%](../results/charts/speech_dev.svg)

## Setup

| Part | Choice |
|---|---|
| Task | Turn English meeting speech into text ([AMI](https://huggingface.co/datasets/edinburghcstr/ami), headset microphones, CC BY 4.0) |
| Teacher | `openai/whisper-medium.en` (about 764 million parameters), used as it is |
| Student | `openai/whisper-tiny.en` (about 38 million parameters, 20 times smaller) |
| Training data | 19,984 utterances of 1 to 30 seconds, from 14 files spread over the training split |
| Dev data | 2,000 utterances from the validation split |
| Training | One run per method, 4 passes; the best pass on dev is kept |
| Score | **Word error rate** (lower is better), after Whisper's English text normalisation |

## Results on dev

2,000 utterances (`results_dev.json`).

| Model | Word error rate | Best pass |
|---|---|---|
| **B: fine-tuning on human transcripts** | **15.32%** | 4 |
| H-70: 70% SFT + 30% KD | 16.54% | 2 |
| Teacher `medium.en`, not trained on AMI | 17.26% | - |

- The hybrid made **1.22 points more word errors** than fine-tuning (95% interval
  0.76 to 1.70, from drawing the dev utterances again at random).
- It made 0.72 points fewer word errors than the teacher.
- The weaker teacher is a likely reason, which is not proven here.

## Step 1: speed check

`stt_speed_check.ipynb`, 391 validation utterances, before any training:

| Model | Word error rate |
|---|---|
| `tiny.en` | 23.4% |
| `small.en` | 15.5% |
| `medium.en` | 14.5% |

All three share the same tokens, so probability distillation is possible. The
teacher's 20 most likely tokens covered 98.9% of its probability.

## Step 2: fine-tuning and the teacher gate

`stt_distillation.ipynb` trains `B`, then continues to distillation only if the
teacher makes at least 2 points fewer word errors than `B`. It did not (17.26%
against 15.32%), so the run stopped there.

| Run (planned) | The student learns from | Status |
|---|---|---|
| `B` | Human transcripts | Done |
| `C-text` | The teacher's transcripts | Not run |
| `C-logit` | The teacher's token probabilities | Not run |
| `C-combined` | Both | Not run |

## Step 3: the 70/30 hybrid

`stt_hybrid.ipynb` uses both losses on every utterance:
`total = 0.7 * SFT + 0.3 * KD`, with T = 2 and the teacher's top 50 tokens. The
teacher reads the same human transcript, so both losses sit on the same token
positions. It reuses `B` and stops if the data differs from step 2. Weights are
set by `sft_weights` in `config.json`. More: [hybrid method](../docs/hybrid-sft-kd.md).

## Safety checks

| Check | Why |
|---|---|
| Loudness | The AMI audio is stored as decimal samples; an early version read it as whole numbers and trained on silence. The run now stops if the audio is silent or very quiet |
| Teacher sound check | The untouched teacher must reach at most 35% word errors on 100 utterances before any training |
| Preflight | Every step runs on a few utterances and must change the weights |
| Same data | The hybrid run must reproduce the data of the fine-tuning run |

## Run it

Create a Kaggle notebook from the `.ipynb` file, choose **GPU T4 x2**, turn
**Internet on**, then **Save Version, Save & Run All**. No keys or uploads are
needed. After changing a file here, run `python3 build_notebook.py`.

## Limits

- One training per method, dev scores only.
- Human transcripts are written in capitals without punctuation (lower-cased
  here), while the teacher writes normal sentences. The score ignores case and
  punctuation.
- Only part of AMI is used.
