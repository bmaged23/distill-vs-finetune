"""Teacher requests, answer checks and rate-limit handling. Standard library only."""

import json
import re
import time
import urllib.error
import urllib.request

BATCH_INSTRUCTION = """
You will now receive a JSON list of commands, each with a number "n". Handle each command on its own.
This replaces the reply form above: reply with only a JSON list holding one object per command:
[{"n":1,"intent":"...","slots":[{"name":"...","value":"..."}]}]"""

MAX_WAIT_SECONDS = 600  # a longer wait means a daily limit was reached
MAX_RETRIES = 5


class StopLabeling(Exception):
    """Labeling cannot continue now; finished work is already saved."""


def with_guide(prompt, guide):
    """Extra tagging rules for the teacher only; the student's prompt stays unchanged."""
    return f"{prompt}\n\n{guide.strip()}" if guide.strip() else prompt


def build_messages(system_prompt, utterances):
    """Only the instructions and sentences are sent, never the human labels."""
    if len(utterances) == 1:
        return [{"role": "system", "content": system_prompt}, {"role": "user", "content": utterances[0]}]
    items = [{"n": n, "command": u} for n, u in enumerate(utterances, 1)]
    return [
        {"role": "system", "content": system_prompt + "\n" + BATCH_INSTRUCTION},
        {"role": "user", "content": json.dumps(items, ensure_ascii=False)},
    ]


def build_body(model_id, messages, size):
    return {
        "model": model_id,
        "messages": messages,
        "temperature": 0,
        "reasoning_effort": "low",
        "include_reasoning": False,
        "max_completion_tokens": 1024 + 200 * (size - 1),
    }


def load_json(text):
    text = (text or "").strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    try:
        return json.loads(fenced.group(1) if fenced else text)
    except json.JSONDecodeError:
        return None


def check_answer(answer, sentence, labels, extra_keys=()):
    """Return (clean answer, None) or (None, reason). Correctness is not judged here."""
    if not isinstance(answer, dict) or set(answer) != {"intent", "slots", *extra_keys}:
        return None, "wrong shape"
    if answer["intent"] not in labels["intents"]:
        return None, "unknown intent"
    if not isinstance(answer["slots"], list):
        return None, "slots is not a list"
    slots = []
    for slot in answer["slots"]:
        if not isinstance(slot, dict) or set(slot) != {"name", "value"}:
            return None, "wrong slot shape"
        if slot["name"] not in labels["slots"]:
            return None, "unknown slot name"
        if not isinstance(slot["value"], str) or not slot["value"].strip() or slot["value"] not in sentence:
            return None, "slot value not in sentence"
        slots.append({"name": slot["name"], "value": slot["value"]})
    return {"intent": answer["intent"], "slots": slots}, None


def parse_reply(text, sentences, labels):
    """One (answer, reason) pair per sentence."""
    data = load_json(text)
    if data is None:
        return [(None, "not valid JSON")] * len(sentences)
    if len(sentences) == 1:
        return [check_answer(data, sentences[0], labels)]
    if not isinstance(data, list):
        return [(None, "not a JSON list")] * len(sentences)
    found = {}
    for item in data:
        if isinstance(item, dict) and isinstance(item.get("n"), int):
            found.setdefault(item["n"], []).append(item)
    results = []
    for n, sentence in enumerate(sentences, 1):
        matches = found.get(n, [])
        if len(matches) != 1:
            results.append((None, "missing or repeated number"))
        else:
            results.append(check_answer(matches[0], sentence, labels, extra_keys=("n",)))
    return results


def http_post(url, headers, body):
    """Return (status, response headers, text)."""
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, dict(response.headers), response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read().decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        return 0, {}, str(error)


def send(base_url, api_key, body, post=http_post, sleep=time.sleep, log=print):
    """Send one request, waiting out short rate limits and temporary failures."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "llm-labeler/1.0",
    }
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    url = base_url.rstrip("/") + "/chat/completions"
    failures = 0
    while True:
        status, reply_headers, text = post(url, headers, payload)
        if status == 200:
            data = json.loads(text)
            return data["choices"][0]["message"].get("content") or "", data.get("usage") or {}
        lower = {k.lower(): v for k, v in reply_headers.items()}
        if status == 429:
            try:
                wait = float(lower.get("retry-after", 60))
            except ValueError:
                wait = 60.0
            if wait > MAX_WAIT_SECONDS:
                raise StopLabeling(f"rate limit reached; try again in about {wait / 3600:.1f} hours")
        elif status == 0 or status >= 500:
            wait = 5.0 * 2**failures
        else:
            raise StopLabeling(f"request rejected with HTTP {status}: {text[:300].replace(api_key, '***')}")
        failures += 1
        if failures > MAX_RETRIES:
            raise StopLabeling(f"gave up after {MAX_RETRIES} retries (last status {status})")
        log(f"waiting {wait:.0f}s (status {status})")
        sleep(wait + 1)
