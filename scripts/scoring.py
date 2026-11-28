"""Scores shared by the teacher check and the later evaluation.

An answer is {"intent": str, "slots": [{"name", "value"}]} or None when unusable.
"""

from collections import Counter


def slot_counts(answer):
    return Counter((s["name"], s["value"]) for s in answer["slots"]) if answer else Counter()


def f1(hits, predicted, actual):
    return 2 * hits / (predicted + actual) if predicted + actual else 0.0


def score(pairs):
    """pairs: list of (human answer, model answer or None)."""
    if not pairs:
        return {"rows": 0}
    exact = intent_hits = valid = slot_hits = slot_predicted = slot_actual = 0
    actual, predicted, correct = Counter(), Counter(), Counter()
    for gold, answer in pairs:
        gold_slots, found = slot_counts(gold), slot_counts(answer)
        right_intent = answer is not None and answer["intent"] == gold["intent"]
        valid += answer is not None
        intent_hits += right_intent
        exact += right_intent and found == gold_slots
        slot_hits += sum((gold_slots & found).values())
        slot_predicted += sum(found.values())
        slot_actual += sum(gold_slots.values())
        actual[gold["intent"]] += 1
        if answer is not None:
            predicted[answer["intent"]] += 1
        if right_intent:
            correct[gold["intent"]] += 1
    n = len(pairs)
    return {
        "rows": n,
        "valid_rate": valid / n,
        "exact_match": exact / n,
        "intent_accuracy": intent_hits / n,
        # Averaged over the intents that appear in the human labels.
        "intent_macro_f1": sum(f1(correct[i], predicted[i], actual[i]) for i in actual) / len(actual),
        "slot_f1": f1(slot_hits, slot_predicted, slot_actual),
    }
