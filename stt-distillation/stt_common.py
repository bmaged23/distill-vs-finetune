"""Audio store, tokens, transcription and scoring. Runs on a GPU (Kaggle): needs torch and transformers."""

import json

import stt_plan

RATE = 16000


class Store:
    """Prepared utterances: audio as 16-bit samples in one array, with the transcripts."""

    def __init__(self, path, limit=None):
        import numpy

        with numpy.load(path, allow_pickle=False) as saved:
            self.audio, self.offsets = saved["audio"], saved["offsets"]
            self.text = [str(t) for t in saved["text"]]
        if limit:
            self.text = self.text[:limit]

    def __len__(self):
        return len(self.text)

    def wave(self, index):
        return self.audio[self.offsets[index] : self.offsets[index + 1]].astype("float32") / 32768.0


def processor(name):
    from transformers import WhisperProcessor

    return WhisperProcessor.from_pretrained(name)


def load_model(name_or_folder):
    import torch
    from transformers import WhisperForConditionalGeneration

    return WhisperForConditionalGeneration.from_pretrained(name_or_folder, torch_dtype=torch.float32).to("cuda")


def normalizer(tokenizer):
    """The same spelling and punctuation rules for references and answers before counting word errors."""
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    return EnglishTextNormalizer(getattr(tokenizer, "english_spelling_normalizer", None) or {})


def features(proc, store, indices):
    waves = [store.wave(i) for i in indices]
    return proc.feature_extractor(waves, sampling_rate=RATE, return_tensors="pt").input_features.to("cuda")


def tokenized(proc, texts, max_new_tokens):
    """(decoder inputs, targets, mask) for teacher forcing on these transcripts.

    A leading space matches how Whisper writes its own transcripts. The first target is the fixed
    "no timestamps" token, which is not scored.
    """
    import torch

    tokenizer = proc.tokenizer
    ids = [tokenizer(" " + t.strip()).input_ids for t in texts]
    ids = [i if len(i) <= max_new_tokens + 3 else i[: max_new_tokens + 2] + i[-1:] for i in ids]
    end = tokenizer.eos_token_id
    width = max(len(i) for i in ids)
    padded = torch.tensor([i + [end] * (width - len(i)) for i in ids], device="cuda")
    lengths = torch.tensor([len(i) for i in ids], device="cuda")
    mask = torch.arange(width - 1, device="cuda")[None] < (lengths - 1)[:, None]
    mask[:, 0] = False
    return padded[:, :-1], padded[:, 1:], mask


def transcribe(model, proc, store, indices, config, batch_size=16, log=None):
    import torch

    model.eval()
    answers = []
    for start in range(0, len(indices), batch_size):
        part = indices[start : start + batch_size]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            output = model.generate(
                features(proc, store, part), max_new_tokens=config["max_new_tokens"], do_sample=False, num_beams=1
            )
        answers += proc.tokenizer.batch_decode(output, skip_special_tokens=True)
        if log and (start // batch_size) % 25 == 0:
            log(f"transcribed {len(answers)}/{len(indices)}")
    return answers


def score(proc, references, answers):
    """Word error rate over all utterances, with the errors and words of each one for later comparisons."""
    clean = normalizer(proc.tokenizer)
    references = [clean(r) for r in references]
    answers_clean = [clean(a) for a in answers]
    each = [
        [stt_plan.word_errors(r.split(), a.split()), len(r.split())]
        for r, a in zip(references, answers_clean, strict=True)
    ]
    return {**stt_plan.error_rate(references, answers_clean), "per_utterance": each}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding="utf-8")
