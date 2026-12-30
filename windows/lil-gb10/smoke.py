"""Functional smoke for the candidate server (gate G2). Stdlib only; writes one JSON receipt.

Required checks run with thinking off (Flare serves DeepSeek V4/V4.1 with thinking on by default,
and a forced tool_choice with thinking is Flare #1137): model listed, exact arithmetic answer,
streamed answer with usage, forced tool call with exactly the expected arguments. Informational
(recorded, never gating): reasoning output with reasoning_effort=high.

--dsml-trials N adds the tool-calling slice (TODO M-4), each check N times at temperature 1.0, top_p 1.0 and
thinking off, and one informational trial with thinking on. Required, each N of N: a tool round trip through
a tool result; a named tool_choice among two tools; tool_choice "required" on a prompt that needs no tool;
a json_schema response_format that validates. Informational: two calls in parallel. Flare v0.7.11 treats a
named or required choice as auto (#1137, fixed by #1164 in v0.8.0), so those two can fail on a v0.7.11 arm.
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


WEATHER = {"type": "function", "function": {
    "name": "get_temperature", "description": "Read a city's temperature in Celsius.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"], "additionalProperties": False}}}
TIME = {"type": "function", "function": {
    "name": "get_local_time", "description": "Read a city's local time.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"], "additionalProperties": False}}}
SHIP = {"type": "object", "properties": {"name": {"type": "string"}, "crew": {"type": "integer"},
                                         "ports": {"type": "array", "items": {"type": "string"}}},
        "required": ["name", "crew", "ports"], "additionalProperties": False}


def conforms(value, schema):
    """The json_schema subset SHIP uses: object, string, integer, array; required and no extra keys."""
    kind = schema["type"]
    if kind == "object":
        return (isinstance(value, dict) and set(schema["required"]) <= set(value)
                and set(value) <= set(schema["properties"])
                and all(conforms(value[k], schema["properties"][k]) for k in value))
    if kind == "array":
        return isinstance(value, list) and all(conforms(v, schema["items"]) for v in value)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, str)


def dsml_checks(base, model, think=False):
    """(name, required, function) for the tool-calling slice; thinking on is always informational."""

    def body(content, **extra):
        messages = content if isinstance(content, list) else [{"role": "user", "content": content}]
        return {"model": model, "messages": messages, "temperature": 1.0, "top_p": 1.0, "max_tokens": 2048,
                "reasoning_effort": "high" if think else "none", **extra}

    def message(reply):
        return reply["choices"][0]["message"]

    def calls(reply):
        return message(reply).get("tool_calls") or []

    def round_trip():
        ask = [{"role": "user", "content": "What is the temperature in Oslo? Use the tool, then answer in one sentence."}]
        first = call(base, "/v1/chat/completions", body(ask, tools=[WEATHER]))
        tool_calls = calls(first)
        if len(tool_calls) != 1 or tool_calls[0]["function"]["name"] != "get_temperature":
            raise ValueError(f"expected one get_temperature call, got {tool_calls}")
        reply = [*ask, {"role": "assistant", "content": message(first).get("content") or "", "tool_calls": tool_calls},
                 {"role": "tool", "tool_call_id": tool_calls[0]["id"], "content": "-7"}]
        second = message(call(base, "/v1/chat/completions", body(reply, tools=[WEATHER])))
        text = second.get("content") or ""
        if second.get("tool_calls") or "7" not in text:
            raise ValueError(f"the answer does not use the tool result: {text[-200:]!r}")
        return {"answer": text[-120:]}

    def named():
        reply = call(base, "/v1/chat/completions", body(
            "What is the temperature in Lima?", tools=[WEATHER, TIME],
            tool_choice={"type": "function", "function": {"name": "get_local_time"}}))
        names = [c["function"]["name"] for c in calls(reply)]
        if names != ["get_local_time"]:
            raise ValueError(f"named get_local_time, got {names}")
        return {"arguments": json.loads(calls(reply)[0]["function"]["arguments"])}

    def required():
        reply = call(base, "/v1/chat/completions", body("Say hello.", tools=[WEATHER], tool_choice="required"))
        if not calls(reply):
            raise ValueError(f"tool_choice required gave no call: {(message(reply).get('content') or '')[-120:]!r}")
        return {"names": [c["function"]["name"] for c in calls(reply)]}

    def schema():
        reply = call(base, "/v1/chat/completions", body(
            "Invent one ship with its crew size and three ports of call.",
            response_format={"type": "json_schema", "json_schema": {"name": "ship", "strict": True, "schema": SHIP}}))
        value = json.loads(message(reply).get("content") or "")
        if not conforms(value, SHIP):
            raise ValueError(f"does not match the schema: {value}")
        return {"keys": sorted(value)}

    def parallel():
        reply = call(base, "/v1/chat/completions", body(
            "Get the temperature in Oslo and in Lima. Call the tool for both cities at once.", tools=[WEATHER],
            parallel_tool_calls=True))
        cities = sorted(json.loads(c["function"]["arguments"]).get("city", "").lower() for c in calls(reply))
        if cities != ["lima", "oslo"]:
            raise ValueError(f"expected two calls, Lima and Oslo, got {cities}")
        return {"cities": cities}

    suffix = "_thinking" if think else ""
    return [(f"dsml_round_trip{suffix}", not think, round_trip), (f"dsml_named_choice{suffix}", not think, named),
            (f"dsml_required_choice{suffix}", not think, required), (f"dsml_json_schema{suffix}", not think, schema),
            (f"dsml_parallel{suffix}", False, parallel)]


def run(base, model, dsml_trials=0):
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
    for trial in range(dsml_trials):
        for name, required, function in dsml_checks(base, model):
            check(f"{name}#{trial + 1}", required, function)
    if dsml_trials:
        for name, required, function in dsml_checks(base, model, think=True):
            check(name, required, function)
    return results


def summary(results):
    """Pass counts per check name, trials folded together."""
    counts = {}
    for r in results:
        name = r["name"].split("#")[0]
        passed, total = counts.get(name, (0, 0))
        counts[name] = (passed + r["passed"], total + 1)
    return {name: f"{p}/{t}" for name, (p, t) in counts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dsml-trials", type=int, default=0, help="tool-calling slice trials (20 for a Flare window)")
    args = parser.parse_args()
    results = run(args.base.rstrip("/"), args.model, args.dsml_trials)
    passed = all(r["passed"] for r in results if r["required"])
    args.out.write_text(json.dumps({"passed": passed, "summary": summary(results), "checks": results}, indent=2) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
