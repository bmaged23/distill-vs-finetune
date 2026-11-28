"""Turn formatted examples into token ids for Qwen3 training."""

IGNORE = -100  # token positions the loss skips


def prompt_text(example, tokenizer):
    """The instructions and sentence in the chat template, ready for the model to answer."""
    return tokenizer.apply_chat_template(
        example["messages"][:2], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def encode(example, tokenizer):
    """Prompt tokens are masked, so the model is graded only on its answer."""
    answer = example["messages"][2]
    prompt = prompt_text(example, tokenizer)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer["content"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return {"input_ids": prompt_ids + answer_ids, "labels": [IGNORE] * len(prompt_ids) + answer_ids}


def pad_batch(items, pad_id):
    """Pad on the right, only up to the longest example in the batch."""
    width = max(len(i["input_ids"]) for i in items)

    def pad(values, fill):
        return values + [fill] * (width - len(values))

    return {
        "input_ids": [pad(i["input_ids"], pad_id) for i in items],
        "labels": [pad(i["labels"], IGNORE) for i in items],
        "attention_mask": [pad([1] * len(i["input_ids"]), 0) for i in items],
    }
