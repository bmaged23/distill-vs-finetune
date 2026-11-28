# What to distill: research notes (2026-11-28)

Decision: use the MASSIVE voice-assistant commands (English and Arabic first).

Scope: a few web searches and page reads, not a full literature review.
Paper and model-card numbers are self-reported and not reproduced here.

| Task | Human labels for a fair comparison | Fit for a 0.6B student | Evidence found |
|---|---|---|---|
| General function calling | Not confirmed; datasets not checked | Good | [STAR](https://arxiv.org/pdf/2602.03022): BFCLv3 51.70 vs 47.33 base; [smart-home model](https://huggingface.co/distil-labs/distil-home-assistant-qwen3): 96.7% tool-call accuracy from a gpt-oss-120b teacher |
| Text-to-SQL | Dataset not checked | Harder | [SQuaD-SQL](https://arxiv.org/pdf/2607.08161) reports about 86.5% with a 1.5B student |
| Math / reasoning | Dataset not checked | Likely weak; long outputs use many teacher tokens | No result found |

General: [DistillER](https://arxiv.org/html/2602.05452) (entity resolution)
studies fine-tuning on noisy teacher labels. No study found that compares
distillation with fine-tuning across tasks for models under 1B.

