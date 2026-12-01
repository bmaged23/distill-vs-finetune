"""Speed and fit check before the speech-to-text experiment. Runs on one Kaggle T4.

    python stt_speed_check.py --out DIR [--utterances 400]

Measures, on utterances from the AMI meeting recordings (validation split, headset microphones):
  - whether the Whisper models share the same tokens
  - word error rate of tiny.en (student), small.en and medium.en (teacher candidates) before any training
  - time, memory and storage for the teacher's token probabilities
  - time and memory per training step of the student (labels and probabilities) and of the teacher (LoRA)
Each part is recorded separately, so one failure does not hide the others. Nothing here is a result of the
experiment: no model is kept.
"""

import argparse
import io
import json
import sys
import time
import traceback
from pathlib import Path

DATASET = "edinburghcstr/ami"
FILE = "ihm/validation-00000-of-00005.parquet"
MODELS = ["openai/whisper-tiny.en", "openai/whisper-small.en", "openai/whisper-medium.en"]
STUDENT, TEACHER = MODELS[0], MODELS[-1]
RATE = 16000
SHORTEST, LONGEST = 1.0, 30.0  # seconds
MAX_NEW_TOKENS = 225
TOP_K = (1, 10, 20, 50)


def word_errors(reference, answer):
    """Fewest word substitutions, deletions and insertions that turn the reference into the answer."""
    previous = list(range(len(answer) + 1))
    for i, expected in enumerate(reference, 1):
        current = [i]
        for j, found in enumerate(answer, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (expected != found)))
        previous = current
    return previous[-1]


def error_rate(references, answers):
    """Word errors divided by reference words over all utterances. Utterances without reference words are skipped."""
    errors, words, used = 0, 0, 0
    for reference, answer in zip(references, answers, strict=True):
        expected = reference.split()
        if not expected:
            continue
        errors += word_errors(expected, answer.split())
        words += len(expected)
        used += 1
    return {"word_error_rate": errors / words, "utterances": used, "words": words}


def choose(durations, count):
    """The first `count` utterances whose length is within the limits."""
    return [i for i, seconds in enumerate(durations) if SHORTEST <= seconds <= LONGEST][:count]


def storage_gb(utterances, tokens_per_utterance, top_k):
    """Size of saved probabilities: a 4-byte token number and a 2-byte value for each kept token."""
    return utterances * tokens_per_utterance * top_k * 6 / 1e9


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--utterances", type=int, default=400)
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args(argv)

    import pyarrow.parquet as parquet
    import soundfile
    import torch
    import transformers
    from huggingface_hub import hf_hub_download
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    if not torch.cuda.is_available():
        raise SystemExit("no GPU found: choose the GPU T4 x2 accelerator")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    versions = {"torch": torch.__version__, "transformers": transformers.__version__}
    report = {"dataset": f"{DATASET}/{FILE}", "gpu": torch.cuda.get_device_name(0), "versions": versions, "errors": {}}
    state = {}

    def save():
        (out / "speed_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    def part(name, work):
        """Run one measurement; record its numbers, time and peak GPU memory, or its error."""
        print(f"=== {name}", flush=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.time()
        try:
            result = work()
            result.update(seconds=round(time.time() - started, 1),
                          peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))  # fmt: skip
            report[name] = result
            print(f"RESULT {name} {json.dumps(result)[:700]}", flush=True)
        except Exception:
            report["errors"][name] = traceback.format_exc()[-3000:]
            print(f"ERROR in {name}\n{report['errors'][name]}", flush=True)
        save()

    def data():
        path = hf_hub_download(DATASET, FILE, repo_type="dataset")
        table = parquet.read_table(path, columns=["text", "audio", "begin_time", "end_time"])
        durations = [e - b for b, e in zip(table["begin_time"].to_pylist(), table["end_time"].to_pylist(), strict=True)]
        keep = choose(durations, args.utterances)
        audio = table["audio"].take(keep).to_pylist()
        state["audio"] = []
        for item in audio:
            wave, rate = soundfile.read(io.BytesIO(item["bytes"]), dtype="float32")
            if rate != RATE:
                raise ValueError(f"unexpected sample rate {rate}")
            state["audio"].append(wave)
        state["text"] = table["text"].take(keep).to_pylist()
        seconds = sum(len(w) for w in state["audio"]) / RATE
        return {"rows_in_file": table.num_rows, "within_limits": len(choose(durations, len(durations))),
                "used": len(keep), "audio_minutes": round(seconds / 60, 1),
                "examples": state["text"][:5]}  # fmt: skip

    def processors():
        state["processor"] = {name: WhisperProcessor.from_pretrained(name) for name in MODELS}
        vocabularies = [p.tokenizer.get_vocab() for p in state["processor"].values()]
        tokenizer = state["processor"][STUDENT].tokenizer
        spelling = getattr(tokenizer, "english_spelling_normalizer", None) or {}
        state["normalize"] = EnglishTextNormalizer(spelling)
        state["references"] = [state["normalize"](t) for t in state["text"]]
        return {"same_tokens": all(v == vocabularies[0] for v in vocabularies), "vocabulary": len(vocabularies[0]),
                "empty_references": sum(not r for r in state["references"])}  # fmt: skip

    def load(name):
        return WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=torch.float32).to("cuda").eval()

    def features(name, indices):
        waves = [state["audio"][i] for i in indices]
        extractor = state["processor"][name].feature_extractor
        return extractor(waves, sampling_rate=RATE, return_tensors="pt").input_features.to("cuda")

    def groups(size, count=None):
        count = count or len(state["audio"])
        return [list(range(i, min(i + size, count))) for i in range(0, count, size)]

    def transcribe(name):
        model, tokenizer = load(name), state["processor"][name].tokenizer
        answers, started = [], time.time()
        for indices in groups(16):
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                output = model.generate(features(name, indices), max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                        num_beams=1)  # fmt: skip
            answers += tokenizer.batch_decode(output, skip_special_tokens=True)
            print(f"{name}: {len(answers)}/{len(state['audio'])}", flush=True)
        spent = time.time() - started
        state.setdefault("answers", {})[name] = answers
        scores = error_rate(state["references"], [state["normalize"](a) for a in answers])
        size = sum(p.numel() for p in model.parameters())
        return {**scores, "parameters": size, "utterances_per_second": round(len(answers) / spent, 2),
                "examples": answers[:5]}  # fmt: skip

    def tokenized(name, texts):
        """(decoder inputs, targets, mask) for teacher forcing on these transcripts."""
        tokenizer = state["processor"][name].tokenizer
        ids = [tokenizer(t.strip()).input_ids[: MAX_NEW_TOKENS + 3] for t in texts]
        end = tokenizer.eos_token_id
        width = max(len(i) for i in ids)
        padded = torch.tensor([i + [end] * (width - len(i)) for i in ids], device="cuda")
        lengths = torch.tensor([len(i) for i in ids], device="cuda")
        mask = torch.arange(width - 1, device="cuda")[None] < (lengths - 1)[:, None]
        mask[:, 0] = False  # the first target is the fixed "no timestamps" token
        return padded[:, :-1], padded[:, 1:], mask

    def probabilities():
        model = load(TEACHER)
        texts = state["answers"][TEACHER]
        covered = {k: 0.0 for k in TOP_K}
        number, entropy, started = 0, 0.0, time.time()
        for indices in groups(16):
            inputs, _, mask = tokenized(TEACHER, [texts[i] for i in indices])
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                logits = model(features(TEACHER, indices), decoder_input_ids=inputs).logits.float()
            log_p = logits[mask].log_softmax(-1)
            p = log_p.exp()
            entropy -= (p * log_p).sum().item()
            top = p.topk(max(TOP_K), -1).values.cumsum(-1)
            for k in TOP_K:
                covered[k] += top[:, k - 1].sum().item()
            number += len(log_p)
        per_utterance = number / len(state["audio"])
        return {"tokens_per_utterance": round(per_utterance, 1), "entropy": round(entropy / number, 4),
                "top_k_probability": {k: round(v / number, 5) for k, v in covered.items()},
                "utterances_per_second": round(len(state["audio"]) / (time.time() - started), 2),
                "storage_gb_30000_utterances_top20": round(storage_gb(30000, per_utterance, 20), 3)}  # fmt: skip

    def training(name, size, kind, lora=False):
        model = load(name)
        if lora:
            from peft import LoraConfig, get_peft_model

            config = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "out_proj",
                                                                    "fc1", "fc2"])  # fmt: skip
            model = get_peft_model(model, config)
        model.train()
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=1e-5)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024)
        choices = [g for g in groups(size) if len(g) == size]
        before = [p.detach().clone() for p in trainable[-3:]]
        losses, skipped, started = [], 0, None
        for step in range(args.steps):
            indices = choices[step % len(choices)]
            inputs, targets, mask = tokenized(name, [state["text"][i].lower() for i in indices])
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_features=features(name, indices), decoder_input_ids=inputs).logits
                chosen = logits[mask].float()
                if kind == "probabilities":
                    # Stand-in targets: the cost of the loss is what matters here, not what it learns.
                    other = chosen.detach().roll(1, 0)
                    loss = 4.0 * torch.nn.functional.kl_div(
                        (chosen / 2.0).log_softmax(-1), (other / 2.0).log_softmax(-1),
                        reduction="batchmean", log_target=True)  # fmt: skip
                else:
                    loss = torch.nn.functional.cross_entropy(chosen, targets[mask])
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += scaler.get_scale() < scale
            losses.append(round(loss.item(), 4))
            if step == 1:
                torch.cuda.synchronize()
                started = time.time()
            if step % 5 == 4 or step == 0:
                print(f"step {step + 1}/{args.steps} loss {losses[-1]} skipped {skipped}", flush=True)
        torch.cuda.synchronize()
        per_step = (time.time() - started) / max(1, args.steps - 2)
        if all(torch.equal(a, b.detach()) for a, b in zip(before, trainable[-3:], strict=True)):
            raise RuntimeError(f"the weights did not change ({skipped} of {args.steps} steps overflowed)")
        return {"batch": size, "steps": args.steps, "skipped_steps": int(skipped),
                "seconds_per_step": round(per_step, 3), "utterances_per_second": round(size / per_step, 1),
                "trainable_parameters": sum(p.numel() for p in trainable),
                "first_loss": losses[0], "last_loss": losses[-1]}  # fmt: skip

    part("data", data)
    part("tokens", processors)
    for model_name in MODELS:
        part(f"before_training_{model_name.split('whisper-')[1]}", lambda name=model_name: transcribe(name))
    part("teacher_probabilities", probabilities)
    part("student_training_labels", lambda: training(STUDENT, 16, "labels"))
    part("student_training_probabilities", lambda: training(STUDENT, 16, "probabilities"))
    part("teacher_training_lora", lambda: training(TEACHER, 4, "labels", lora=True))
    save()
    print("SUMMARY")
    for name in MODELS:
        key = f"before_training_{name.split('whisper-')[1]}"
        if key in report:
            print(f"  {name:26s} word error rate {report[key]['word_error_rate']:.4f}")
    print("failed parts:", list(report["errors"]) or "none")
    sys.exit(1 if report["errors"] else 0)


if __name__ == "__main__":
    main()
