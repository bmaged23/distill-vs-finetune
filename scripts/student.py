"""Load the student model named in configs/training.json."""

import json
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "training.json"


def default_model_id(config_path=CONFIG):
    return json.loads(Path(config_path).read_text(encoding="utf-8"))["model_id"]


def load(model_id):
    """Return (model, tokenizer). Weights come in the checkpoint's own precision."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    config = AutoConfig.from_pretrained(model_id)
    # Qwen3.5 checkpoints are vision-language models; only their text part is trained and used here.
    multimodal = any(name.endswith("ForConditionalGeneration") for name in config.architectures or [])
    loader = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    return loader.from_pretrained(model_id), AutoTokenizer.from_pretrained(model_id)
