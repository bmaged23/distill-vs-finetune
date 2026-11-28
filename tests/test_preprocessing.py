"""Tests on made-up rows; no dataset, model or network needed."""

import json
import random
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import encoding  # noqa: E402
import format_examples as fx  # noqa: E402


def row(i, intent="alarm_set", locale="en-US", utt="wake me at nine", slots=None, flags=None):
    return {
        "id": str(i),
        "locale": locale,
        "intent": intent,
        "utt": utt,
        "slots": [{"name": "time", "value": "nine"}] if slots is None else slots,
        "flags": flags or [],
    }


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "".join(m["content"] for m in messages)

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [ord(c) for c in text.replace("<|im_end|>", "$")]}


class FormatTests(unittest.TestCase):
    def test_target_is_compact_json_and_keeps_arabic(self):
        text = fx.target(row(1, utt="صحيني تسعة", slots=[{"name": "time", "value": "تسعة"}]))
        self.assertIn("تسعة", text)
        self.assertEqual(json.loads(text)["slots"], [{"name": "time", "value": "تسعة"}])
        self.assertNotIn(": ", text)

    def test_prompt_lists_labels(self):
        prompt = fx.system_prompt({"intents": ["a", "b"], "slots": ["time"]})
        self.assertIn("Intents: a, b", prompt)
        self.assertIn('{"intent":"..."', prompt)

    def test_balanced_keeps_rare_intents(self):
        rows = [row(i, "common") for i in range(100)] + [row(i, "rare") for i in range(100, 103)]
        picked = fx.balanced(rows, 20, random.Random(0))
        self.assertEqual(Counter(r["intent"] for r in picked), {"common": 17, "rare": 3})

    def test_balanced_stops_when_rows_run_out(self):
        self.assertEqual(len(fx.balanced([row(1), row(2)], 10, random.Random(0))), 2)

    def test_build_is_disjoint_and_repeatable(self):
        def split(start, n, locale):
            return [row(i, ["a", "b"][i % 2], locale) for i in range(start, start + n)]

        data = {
            loc: {"train": split(0, 5000, loc), "dev": split(5000, 200, loc), "test": split(6000, 700, loc)}
            for loc in fx.LOCALES
        }
        labels, sets = fx.build(data)
        fx.check(labels, sets)
        self.assertEqual(len(sets["core_train"]), 4000)
        self.assertEqual(len(sets["extra_train"]), 4000)
        self.assertEqual(len(sets["teacher_test"]), 1000)
        self.assertEqual(sets, fx.build(data)[1])

    def test_check_catches_leak(self):
        data = {"en-US": {"train": [row(1)], "dev": [row(1)], "test": [row(2)]}}
        with self.assertRaises(AssertionError):
            fx.check(*fx.build(data))


class EncodingTests(unittest.TestCase):
    def test_only_answer_is_graded(self):
        item = fx.example(row(1), "SYS")
        out = encoding.encode(item, FakeTokenizer())
        graded = [i for i, label in zip(out["input_ids"], out["labels"], strict=True) if label != encoding.IGNORE]
        self.assertEqual("".join(map(chr, graded)), item["messages"][2]["content"] + "$")
        self.assertEqual(len(out["input_ids"]), len(out["labels"]))

    def test_padding(self):
        batch = encoding.pad_batch(
            [{"input_ids": [1], "labels": [1]}, {"input_ids": [2, 3], "labels": [-100, 3]}], pad_id=0
        )
        self.assertEqual(batch["input_ids"], [[1, 0], [2, 3]])
        self.assertEqual(batch["labels"], [[1, -100], [-100, 3]])
        self.assertEqual(batch["attention_mask"], [[1, 0], [1, 1]])


if __name__ == "__main__":
    unittest.main()
