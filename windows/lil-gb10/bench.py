"""Exact-token cold-prefill and decode matrix for a Flare server (the AGENTS.md speed smoke).

Adapted from the b12x kit's flare_bench.py with the same prompts, seed and decode budget, so the
receipts line up with the GLM T receipts. Differences: Flare only, no arm-evidence pairing, and a
core without speculative decoding records null acceptance with a reason instead of failing.
Prefill uses raw token IDs and must observe zero cached tokens. This collects evidence; it does
not make an adoption decision.
"""
import argparse
import hashlib
import http.client
import itertools
import json
import random
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from spec_metrics import counter_delta, parse_counters, parse_per_position, per_position_delta


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def vocabulary(tokenizer):
    doc = json.loads(Path(tokenizer).read_text())
    special = {t["id"] for t in doc.get("added_tokens", []) if t.get("special")}
    vocab = doc["model"]["vocab"]
    pairs = vocab.items() if isinstance(vocab, dict) else ((v[0], i) for i, v in enumerate(vocab))
    ids = [i for token, i in pairs if i not in special and token.startswith(("Ġ", "▁"))
           and token[1:].isascii() and token[1:].isalpha() and 3 <= len(token[1:]) <= 12]
    if len(ids) < 256:
        raise ValueError("insufficient ordinary word tokens in pinned tokenizer")
    return sorted(set(ids))


def prompt_ids(vocab, length, identity):
    rng = random.Random(digest(identity))
    return rng.choices(vocab, k=length)


def stream(base, route, body):
    request = urllib.request.Request(base + route, json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.perf_counter()
    first = None
    usage = None
    text = []
    arrivals = []
    done = False
    finish = None
    with urllib.request.urlopen(request, timeout=1800) as response:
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
                raise ValueError(str(chunk["error"]))
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                piece = choice.get("text") or delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                if piece:
                    arrivals.append(time.perf_counter())
                    if first is None:
                        first = arrivals[-1]
                    text.append(piece)
    end = time.perf_counter()
    if not done or first is None or not usage or not usage.get("completion_tokens"):
        raise ValueError("incomplete stream, output or usage evidence")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if type(cached) is not int or cached < 0:
        raise ValueError("cached-token observation missing or invalid")
    span = end - first
    gaps = sorted((b - a) * 1000 for a, b in itertools.pairwise(arrivals))
    return {"prompt_tokens": usage["prompt_tokens"], "cached_tokens": cached,
            "completion_tokens": usage["completion_tokens"], "ttft_s": first - start,
            "p99_itl_ms": gaps[(99 * len(gaps) - 1) // 100] if gaps else None,
            "elapsed_s": end - start, "decode_span_s": span,
            "decode_tok_s": usage["completion_tokens"] / span if span > 0 else None,
            "finish_reason": finish,
            "output_sha256": hashlib.sha256("".join(text).encode()).hexdigest()}


def validate_prefill(rows, length):
    if any(row["prompt_tokens"] != length or row["cached_tokens"] != 0 for row in rows):
        raise ValueError("prefill exact-length or observed cold-cache contract failed")


def server_cap(base, model):
    """The served model's per-request token cap from /v1/models (max_model_len), or None if not reported."""
    with urllib.request.urlopen(base + "/v1/models", timeout=30) as response:
        models = json.load(response).get("data") or []
    cap = next((m for m in models if m.get("id") == model), {}).get("max_model_len")
    return int(cap) if cap is not None else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--lengths", default="8192,16384,32768,65536,131072")
    parser.add_argument("--concurrency", default="1,2,4,8")
    parser.add_argument("--decode-tokens", type=int, default=200)
    parser.add_argument("--slot-cap", type=int, required=True)
    args = parser.parse_args()
    args.base = args.base.rstrip("/")
    if args.reps < 1 or args.decode_tokens < 2:
        parser.error("positive reps and decode budget >=2 required")
    vocab = vocabulary(args.tokenizer)
    cap = server_cap(args.base, args.model)
    skipped = 0
    manifest = {"max_model_len": cap, "schema": 1, "engine": "flare", "seed": args.seed, "model": args.model,
                "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
                "temperature": 1.0, "top_p": 0.95, "slot_cap": args.slot_cap,
                "reps": args.reps, "decode_budget": args.decode_tokens,
                "decode_rate_definition": "completion_tokens / (stream_end - first_output); includes first burst",
                "p99_itl_definition": "p99 gap between non-empty SSE chunks (a chunk may carry several tokens)",
                "qualification": "measurement only; no adoption decision"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as output:
        output.write(json.dumps({"manifest": manifest}) + "\n")
        output.flush()

        def body(seed):
            return {"model": args.model, "temperature": 1.0, "top_p": 0.95, "seed": seed,
                    "stream": True, "stream_options": {"include_usage": True}}

        warm = body(args.seed)
        warm.update(prompt=prompt_ids(vocab, 128, [args.seed, "warm"]), max_tokens=8)
        stream(args.base, "/v1/completions", warm)

        def batch(route, bodies):
            barrier = threading.Barrier(len(bodies))

            def worker(item):
                barrier.wait(timeout=30)
                row = stream(args.base, route, item)
                row["input_sha256"] = digest(item)
                return row

            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=len(bodies)) as pool:
                rows = list(pool.map(worker, bodies))
            return rows, time.perf_counter() - start

        def emit(row):
            output.write(json.dumps(row) + "\n")
            output.flush()
            print(json.dumps({k: v for k, v in row.items() if k != "requests"}), flush=True)

        def metrics():  # optional evidence: a failure is recorded, never fatal to the run
            try:
                with urllib.request.urlopen(args.base + "/metrics", timeout=10) as response:
                    raw = response.read().decode()
                return parse_counters(raw, "flare"), parse_per_position(raw)
            except (OSError, ValueError, http.client.HTTPException) as error:  # e.g. no draft counters
                return {"unavailable": str(error)}, {}

        def speculative(before, after):
            if "unavailable" in before or "unavailable" in after:
                return {"speculative_delta": None, "acceptance_length": None, "draft_accept_rate": None,
                        "speculative_note": before.get("unavailable") or after.get("unavailable")}
            try:
                delta = counter_delta(before, after, "flare")
            except ValueError as error:
                return {"speculative_delta": None, "acceptance_length": None, "draft_accept_rate": None,
                        "speculative_note": str(error)}
            return {"speculative_delta": delta, "acceptance_length": 1 + delta["accepted"] / delta["drafts"],
                    "draft_accept_rate": delta["accepted"] / delta["draft_tokens"]}

        for rep in range(args.reps):
            for concurrency in map(int, args.concurrency.split(",")):
                for length in map(int, args.lengths.split(",")):
                    if cap is not None and length + 1 > cap:  # prompt plus the one generated token
                        skipped += 1
                        emit({"kind": "prefill", "rep": rep, "concurrency": concurrency, "length": length,
                              "slot_cap": args.slot_cap, "skipped": f"exceeds the server's max_model_len {cap}"})
                        continue
                    bodies = []
                    for i in range(concurrency):
                        item = body(args.seed + i)
                        item.update(prompt=prompt_ids(vocab, length, [args.seed, rep, concurrency, length, i]), max_tokens=1)
                        bodies.append(item)
                    rows, wall = batch("/v1/completions", bodies)
                    validate_prefill(rows, length)
                    for row in rows:
                        row["prefill_tok_s"] = row["prompt_tokens"] / row["ttft_s"]
                    emit({"kind": "prefill", "rep": rep, "concurrency": concurrency,
                          "length": length, "slot_cap": args.slot_cap, "wall_s": wall, "requests": rows})
                for task, prompt in (("prose", "Write a detailed account of a voyage across the Pacific Ocean."),
                                     ("code", "Write a Python LRU cache with tests and explain its complexity.")):
                    bodies = []
                    for i in range(concurrency):
                        item = body(args.seed + i)
                        nonce = digest([args.seed, rep, concurrency, task, i])[:24]
                        item.update(messages=[{"role": "user", "content": f"Session {nonce}. {prompt}"}], max_tokens=args.decode_tokens)
                        bodies.append(item)
                    before, before_pos = metrics()
                    rows, wall = batch("/v1/chat/completions", bodies)
                    after, after_pos = metrics()
                    record = {"kind": "decode", "task": task, "rep": rep, "concurrency": concurrency,
                              "slot_cap": args.slot_cap, "wall_s": wall, "requests": rows,
                              "aggregate_tok_s": sum(r["completion_tokens"] for r in rows) / wall,
                              **speculative(before, after)}
                    if "unavailable" not in before and "unavailable" not in after and (before_pos or after_pos):
                        try:
                            record["per_position_acceptance"] = per_position_delta(before_pos, after_pos)
                        except ValueError as error:
                            record["per_position_note"] = str(error)
                    emit(record)
    if skipped:  # the matrix is incomplete: G4 fails, but every other row is already written
        raise SystemExit(f"{skipped} prefill rows skipped: longer than the server's max_model_len {cap}")


if __name__ == "__main__":
    main()
