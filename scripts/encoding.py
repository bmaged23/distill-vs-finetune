"""Turn formatted examples into token ids for Qwen3 training."""

IGNORE = -100  # token positions the loss skips


def prompt_text(example, tokenizer):
    """The instructions and sentence in the chat template, ready for the model to answer."""
    return tokenizer.apply_chat_template(
        example["messages"][:2], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def encode(example, tokenizer):
    """Prompt tokens are masked, so the model is graded only on its answer.

    A row labeled by the teacher keeps the teacher's own answer tokens, with its most likely tokens
    at each answer position. This needs a student with the same tokenizer as the teacher.
    """
    answer = example["messages"][2]
    prompt = prompt_text(example, tokenizer)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    teacher = example.get("teacher")
    if teacher:
        answer_ids = list(teacher["token_ids"])
        decoded = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
        if decoded != answer["content"]:
            raise ValueError("teacher tokens do not spell the teacher answer: is the tokenizer the same?")
    else:
        answer_ids = tokenizer(answer["content"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    item = {"input_ids": prompt_ids + answer_ids, "labels": [IGNORE] * len(prompt_ids) + answer_ids}
    if teacher:
        item["top_ids"], item["top_logprobs"] = teacher["top_ids"], teacher["top_logprobs"]
    return item


def pad_batch(items, pad_id):
    """Pad on the right, only up to the longest example in the batch."""
    width = max(len(i["input_ids"]) for i in items)

    def pad(values, fill):
        return values + [fill] * (width - len(values))

    batch = {
        "input_ids": [pad(i["input_ids"], pad_id) for i in items],
        "labels": [pad(i["labels"], IGNORE) for i in items],
        "attention_mask": [pad([1] * len(i["input_ids"]), 0) for i in items],
    }
    if all("top_ids" in i for i in items):
        # One entry per graded token, row after row: the order in which the loss selects them.
        for name in ("top_ids", "top_logprobs"):
            batch[name] = [position for i in items for position in i[name]]
    return batch
