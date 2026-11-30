# Running on Kaggle

[← Back to the README](../README.md)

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

### Comparison, test and model check

See [Reproduce the project](../README.md#reproduce-the-project) for
`06_teacher_dataset.ipynb`, `07_compare.ipynb`, `08_test.ipynb` and
`09_model_check.ipynb`. The sections below describe the earlier runs.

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
