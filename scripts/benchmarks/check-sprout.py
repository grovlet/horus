"""Check that the model server answers the calls Horus makes (issue #210).

Run it inside the stack before a long evaluation, for llama-server or Sprout:

    docker compose exec -T mas python - < scripts/benchmarks/check-sprout.py
    (PowerShell: Get-Content scripts\\benchmarks\\check-sprout.py | docker compose exec -T mas python -)

It needs only the standard library, and prints one line per check and a
verdict. It checks the model name Horus sends, a strict JSON-schema answer as
MAS asks for it, a streamed answer as the agent reads it, and that the server
keeps no memory from one request to the next.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

BASE = os.environ.get("LLM_VLLM_URL", "http://llm:8080/v1").rstrip("/")
MODEL = os.environ.get("LLM_VLLM_MODEL", "qwen3-4b")
TIMEOUT = 900


def post(body: dict, stream: bool = False):
    request = urllib.request.Request(
        f"{BASE}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    response = urllib.request.urlopen(request, timeout=TIMEOUT)
    return response if stream else json.loads(response.read().decode())


def content(reply: dict) -> str:
    return (reply["choices"][0]["message"].get("content") or "").strip()


def check_models() -> str:
    with urllib.request.urlopen(f"{BASE}/models", timeout=30) as response:
        names = [m.get("id") for m in json.loads(response.read().decode()).get("data", [])]
    return f"served models: {names}"


def check_json_schema() -> str:
    schema = {
        "type": "object",
        "properties": {
            "route": {"type": "string", "enum": ["DIRECT_ANSWER", "SINGLE_AGENT"]},
            "agent": {"type": "string", "enum": ["General-Assistant", "HR-Assistant"]},
        },
        "required": ["route", "agent"],
        "additionalProperties": False,
    }
    reply = post(
        {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": "Route the request. Answer in JSON."},
                {"role": "user", "content": "How many vacation days do employees get?"},
            ],
            "max_tokens": 64,
            "temperature": 0.0,
            "stream": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "route", "strict": True, "schema": schema},
            },
        }
    )
    answer = json.loads(content(reply))
    assert set(answer) == {"route", "agent"}, answer
    assert answer["route"] in schema["properties"]["route"]["enum"], answer
    assert answer["agent"] in schema["properties"]["agent"]["enum"], answer
    return f"strict JSON schema: {answer}"


def check_stream() -> str:
    pieces = []
    with post(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say the word ready."}],
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": True,
        },
        stream=True,
    ) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            delta = json.loads(line[5:])["choices"][0].get("delta", {})
            pieces.append(delta.get("content") or "")
    text = "".join(pieces).strip()
    assert text, "the stream carried no text"
    return f"streamed answer: {text!r}"


def check_no_memory() -> str:
    secret = "Zebulon-4471"
    post(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": f"Remember: my code word is {secret}."}],
            "max_tokens": 32,
            "temperature": 0.0,
        }
    )
    reply = post(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "What is my code word? One word."}],
            "max_tokens": 16,
            "temperature": 0.0,
        }
    )
    assert secret.lower() not in content(reply).lower(), (
        "the server remembered an earlier request: turn its memory off before benchmarking"
    )
    return "no memory between requests"


def main() -> int:
    failed = 0
    for check in (check_models, check_json_schema, check_stream, check_no_memory):
        try:
            print(f"ok    {check.__name__}: {check()}")
        except (AssertionError, KeyError, ValueError, urllib.error.URLError) as error:
            failed += 1
            print(f"FAIL  {check.__name__}: {error}")
    print("ready to benchmark" if not failed else f"{failed} check(s) failed: do not benchmark yet")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
