"""Teacher labeling and scoring, with a fake teacher; no network or key needed."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import label_with_teacher as lt  # noqa: E402
import score_teacher  # noqa: E402
import scoring  # noqa: E402
import teacher  # noqa: E402

LABELS = {"intents": ["alarm_set", "play_music"], "slots": ["time"]}
GOOD = {"intent": "alarm_set", "slots": [{"name": "time", "value": "nine"}]}


def row(i, utt="wake me at nine", locale="en-US"):
    return {
        "id": str(i),
        "locale": locale,
        "messages": [
            {"role": "system", "content": "SYSTEM"},
            {"role": "user", "content": utt},
            {"role": "assistant", "content": json.dumps({"intent": "play_music", "slots": []})},
        ],
    }


def usage(total=100, cached=0):
    return {"prompt_tokens": total - 10, "completion_tokens": 10, "total_tokens": total,
            "prompt_tokens_details": {"cached_tokens": cached}}  # fmt: skip


def batch_reply(answers):
    return json.dumps([{"n": n, **a} for n, a in enumerate(answers, 1)])


@pytest.mark.parametrize(
    "answer",
    [
        {"intent": "nope", "slots": []},
        {"intent": "alarm_set", "slots": [{"name": "color", "value": "nine"}]},
        {"intent": "alarm_set", "slots": [{"name": "time", "value": "ten"}]},
        {"intent": "alarm_set", "slots": [{"name": "time", "value": " "}]},
        {"intent": "alarm_set"},
        ["alarm_set"],
    ],
)
def test_bad_answers_are_rejected(answer):
    assert teacher.check_answer(answer, "wake me at nine", LABELS)[0] is None


def test_good_answer_accepted_even_in_a_code_fence():
    text = "```json\n" + json.dumps(GOOD) + "\n```"
    assert teacher.parse_reply(text, ["wake me at nine"], LABELS) == [(GOOD, None)]


def test_batch_matches_by_number_and_rejects_missing_or_repeated():
    text = json.dumps([{"n": 2, **GOOD}, {"n": 3, **GOOD}, {"n": 3, **GOOD}])
    results = teacher.parse_reply(text, ["wake me at nine"] * 3, LABELS)
    assert [r[0] for r in results] == [None, GOOD, None]


def test_human_labels_are_never_sent(tmp_path):
    sent = []

    def ask(body):
        sent.append(body)
        return json.dumps(GOOD), usage()

    lt.label([row(1)], tmp_path / "out.jsonl", LABELS, "m", 1, 10_000, ask)
    assert "play_music" not in json.dumps(sent[0]["messages"])
    assert [m["role"] for m in sent[0]["messages"]] == ["system", "user"]


def test_retry_once_then_keep_as_invalid(tmp_path):
    replies = iter([batch_reply([GOOD, {"intent": "nope", "slots": []}]), "not json"])
    out = tmp_path / "out.jsonl"
    lt.label([row(1), row(2)], out, LABELS, "m", 2, 10_000, lambda body: (next(replies), usage()))
    records = lt.read_jsonl(out)
    assert [(r["valid"], r["attempts"]) for r in records] == [(True, 1), (False, 2)]
    assert records[1]["raw"] == "not json"


def test_resume_skips_finished_rows_and_rejects_changed_settings(tmp_path):
    out, calls = tmp_path / "out.jsonl", []

    def ask(body):
        calls.append(body)
        return json.dumps(GOOD), usage()

    lt.label([row(1)], out, LABELS, "m", 1, 10_000, ask)
    assert lt.label([row(1), row(2), row(1, locale="ar-SA")], out, LABELS, "m", 1, 10_000, ask) == 2
    assert len(calls) == 3
    with pytest.raises(teacher.StopLabeling):
        lt.label([row(3)], out, LABELS, "other-model", 1, 10_000, ask)


def test_token_budget_stops_the_run(tmp_path):
    rows = [row(i) for i in range(5)]
    done = lt.label(rows, tmp_path / "out.jsonl", LABELS, "m", 1, 150, lambda body: (json.dumps(GOOD), usage()))
    assert done == 2


def test_send_waits_for_short_limits():
    ok = json.dumps({"choices": [{"message": {"content": "hi"}}], "usage": {}})
    replies = iter([(429, {"Retry-After": "7"}, ""), (503, {}, ""), (200, {}, ok)])
    waits = []
    text, _ = teacher.send("http://x", "k", {}, lambda *a: next(replies), waits.append, lambda m: None)
    assert text == "hi"
    assert waits == [8.0, 11.0]


@pytest.mark.parametrize("reply", [(429, {"retry-after": "7200"}, ""), (401, {}, "bad key secret-key")])
def test_send_stops_on_daily_limit_or_rejection_without_printing_key(reply):
    with pytest.raises(teacher.StopLabeling) as stop:
        teacher.send("http://x", "secret-key", {}, lambda *a: reply, lambda s: None, lambda m: None)
    assert "secret-key" not in str(stop.value)


def test_dry_run_sends_nothing(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("network used in a dry run")

    monkeypatch.setattr(teacher.urllib.request, "urlopen", forbidden)
    (tmp_path / "in.jsonl").write_text(json.dumps(row(1)) + "\n", encoding="utf-8")
    (tmp_path / "labels.json").write_text(json.dumps(LABELS), encoding="utf-8")
    args = [str(tmp_path / "in.jsonl"), str(tmp_path / "out.jsonl"), "--labels", str(tmp_path / "labels.json")]
    assert lt.main(args) == 0
    assert "nothing sent" in capsys.readouterr().out
    assert not (tmp_path / "out.jsonl").exists()


def test_key_is_read_from_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    (tmp_path / ".env").write_text('HF_TOKEN=\nGROQ_API_KEY="abc"\n', encoding="utf-8")
    assert lt.read_key(tmp_path / ".env") == "abc"


def test_scores():
    gold = {"intent": "alarm_set", "slots": [{"name": "time", "value": "nine"}]}
    wrong_slot = {"intent": "alarm_set", "slots": []}
    other = {"intent": "play_music", "slots": []}
    result = scoring.score([(gold, gold), (gold, wrong_slot), (other, None)])
    assert result["exact_match"] == pytest.approx(1 / 3)
    assert result["intent_accuracy"] == pytest.approx(2 / 3)
    assert result["valid_rate"] == pytest.approx(2 / 3)
    assert result["intent_macro_f1"] == pytest.approx(0.5)
    assert result["slot_f1"] == pytest.approx(2 / 3)


def test_report_counts_cached_tokens_out():
    outputs = [{"id": "1", "locale": "en-US", "valid": True, "answer": GOOD, "error": None, "attempts": 1}]
    records = [lt.usage_record(usage(total=1000, cached=600), 1)]
    result, errors = score_teacher.report([row(1), row(2)], outputs, records)
    assert result["rows_labeled"] == 1
    assert result["tokens"]["counted_per_label"] == 400
    assert result["tokens"]["estimated_labels_per_day"] == 500
    assert len(errors) == 1


def test_guide_reaches_the_teacher_and_changes_the_run(tmp_path):
    sent, out = [], tmp_path / "out.jsonl"

    def ask(body):
        sent.append(body)
        return json.dumps(GOOD), usage()

    lt.label([row(1)], out, LABELS, "m", 1, 10_000, ask, guide="TAG EVERYTHING")
    assert sent[0]["messages"][0]["content"] == "SYSTEM\n\nTAG EVERYTHING"
    with pytest.raises(teacher.StopLabeling):
        lt.label([row(2)], out, LABELS, "m", 1, 10_000, ask)


def test_guide_examples_are_valid_answers():
    root = Path(__file__).resolve().parents[1]
    lines = (root / "configs" / "teacher_guide.txt").read_text(encoding="utf-8").split("Examples:\n")[1].splitlines()
    assert lines and len(lines) % 2 == 0
    for sentence, reply in zip(lines[::2], lines[1::2], strict=True):
        answer = json.loads(reply)
        labels = {"intents": [answer["intent"]], "slots": [s["name"] for s in answer["slots"]]}
        assert teacher.check_answer(answer, sentence, labels)[1] is None, sentence
