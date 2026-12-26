"""Functional smoke for the candidate server (gate G2). Stdlib only; writes one JSON receipt.

Required checks run with thinking off (Flare serves DeepSeek V4/V4.1 with thinking on by default,
and a forced tool_choice with thinking is Flare #1137): model listed, exact arithmetic answer,
streamed answer with usage, forced tool call with exactly the expected arguments. Informational
(recorded, never gating): reasoning output with reasoning_effort=high.
"""
import argparse
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path


def call(base, route, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + route, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def stream(base, body, timeout=600):
    request = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    pieces, usage, done, finish = [], None, False, None
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                done = True
                break
            chunk = json.loads(payload)
            if "error" in chunk:
                raise ValueError(f"stream error: {chunk['error']}")
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                pieces.append((choice.get("delta") or {}).get("content") or "")
                finish = choice.get("finish_reason") or finish
    return "".join(pieces), usage, done, finish


def run(base, model):
    results = []

    def body(content, **extra):
        return {"model": model, "messages": [{"role": "user", "content": content}],
                "temperature": 0, "max_tokens": 1024, "reasoning_effort": "none", **extra}

    def check(name, required, function):
        started = time.monotonic()
        try:
            detail, passed = function(), True
        except Exception as error:  # noqa: BLE001 - every failure becomes a recorded check
            detail, passed = repr(error), False
        results.append({"name": name, "required": required, "passed": passed,
                        "seconds": round(time.monotonic() - started, 2), "detail": detail})
        print(json.dumps(results[-1]), flush=True)

    def expect(condition, message):
        if not condition:
            raise ValueError(message)

    def models():
        entry = next((m for m in call(base, "/v1/models")["data"] if m["id"] == model), None)
        expect(entry is not None, f"{model} not listed")
        return {k: entry.get(k) for k in ("id", "max_model_len", "owned_by")}

    def arithmetic():
        reply = call(base, "/v1/chat/completions", body("What is 17*23? Reply with the number only."))
        text = (reply["choices"][0]["message"].get("content") or "").strip()
        expect(re.fullmatch(r"\**391\.?\**", text) is not None, f"unexpected answer {text[-200:]!r}")
        return {"content": text, "usage": reply.get("usage")}

    def streamed():
        text, usage, done, finish = stream(base, body("Count from 1 to 5, separated by commas.", stream=True,
                                                      stream_options={"include_usage": True}))
        expect(done and usage and usage.get("completion_tokens"), f"stream incomplete: done={done} usage={usage}")
        expect(re.sub(r"\s", "", text).rstrip(".") == "1,2,3,4,5", f"unexpected stream {text[-200:]!r}")
        return {"content": text, "usage": usage, "finish_reason": finish}

    def tool():
        definition = {"type": "function", "function": {
            "name": "get_temperature", "description": "Read a city's temperature.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                           "required": ["city"], "additionalProperties": False}}}
        reply = call(base, "/v1/chat/completions", body(
            "Use get_temperature to get the temperature in Oslo.", tools=[definition],
            tool_choice={"type": "function", "function": {"name": "get_temperature"}}))
        tool_call = reply["choices"][0]["message"]["tool_calls"][0]
        expect(tool_call["function"]["name"] == "get_temperature", f"wrong tool {tool_call}")
        arguments = json.loads(tool_call["function"]["arguments"])
        expect(set(arguments) == {"city"} and arguments["city"].strip().lower() == "oslo", f"arguments {arguments}")
        return {"arguments": arguments}

    def reasoning():
        reply = call(base, "/v1/chat/completions", body("Is 221 prime? Answer yes or no.", reasoning_effort="high",
                                                        max_tokens=4096))
        message = reply["choices"][0]["message"]
        thought = message.get("reasoning_content") or message.get("reasoning") or ""
        return {"reasoning_chars": len(thought), "content_tail": (message.get("content") or "")[-80:],
                "usage": reply.get("usage")}

    check("models", True, models)
    check("arithmetic_391", True, arithmetic)
    check("stream_with_usage", True, streamed)
    check("forced_tool_call", True, tool)
    check("reasoning_high", False, reasoning)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = run(args.base.rstrip("/"), args.model)
    passed = all(r["passed"] for r in results if r["required"])
    args.out.write_text(json.dumps({"passed": passed, "checks": results}, indent=2) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
