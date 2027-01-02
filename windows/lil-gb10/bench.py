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
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from spec_metrics import counter_delta, metric_sum, parse_counters, parse_per_position, per_position_delta

SAMPLERS = {"deepseek": 1.0, "glm": 0.95}  # top_p at temperature 1.0: DeepSeek's recommended, the GLM-era receipts
# Six kinds of text, after SPEED-Bench's categories: acceptance follows the text, so the gate needs many sequences
# of varied content (window 1, 12-30). Every sequence of a cell also carries its own session nonce.
EDIT_SOURCE = """def f(d, k, x=None):
    r = []
    for i in d:
        if i.get(k) != None:
            if x == None or i[k] > x:
                r.append(i)
    r.sort(key=lambda i: i[k])
    return r"""
TASKS = (("prose", "Write a detailed account of a voyage across the Pacific Ocean."),
         ("code", "Write a Python LRU cache with tests and explain its complexity."),
         ("structured", ("Return only a JSON array of twelve fictional ships, each with name, home port, "
                         "tonnage, crew size, year built and a list of three ports of call.")),
         ("math", ("Solve step by step: a ferry leaves port at 07:40 at 18 knots; a second ferry leaves the same "
                   "port at 08:25 at 23 knots on the same route. When, and how far out, does the second catch the "
                   "first? Check the answer.")),
         ("explain", ("Explain to a new engineer how TCP congestion control works: slow start, congestion "
                      "avoidance, fast retransmit and fast recovery, with a worked example.")),
         ("edit", ("Rewrite this Python function with type hints, a docstring and clear names, keeping its "
                   "behaviour, then show the full new version:\n\n" + EDIT_SOURCE)))
GPU_QUERY = "clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active"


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


def stream(base, route, body, on_first=None):
    """One streamed request, timed. With return_token_ids and return_token_timestamps in the body the row also carries
    the server's own clock: when it took the request, every token's time, and the decode rate between tokens."""
    request = urllib.request.Request(base + route, json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.perf_counter()
    first = None
    usage = None
    text = []
    arrivals = []
    done = False
    finish = None
    times = []
    ingress = None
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
            ingress = (chunk.get("performance") or {}).get("ingress_ns", ingress)
            for choice in chunk.get("choices", []):
                finish = choice.get("finish_reason") or finish
                times.extend(choice.get("token_timestamps_ns") or [])
                delta = choice.get("delta") or {}
                piece = choice.get("text") or delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                if piece:
                    arrivals.append(time.perf_counter())
                    if first is None:
                        first = arrivals[-1]
                        if on_first:
                            on_first()
                    text.append(piece)
    end = time.perf_counter()
    if not done or first is None or not usage or not usage.get("completion_tokens"):
        raise ValueError("incomplete stream, output or usage evidence")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if type(cached) is not int or cached < 0:
        raise ValueError("cached-token observation missing or invalid")
    span = end - first
    gaps = sorted((b - a) * 1000 for a, b in itertools.pairwise(arrivals))
    exact = {}
    if body.get("return_token_timestamps"):
        exact = {"ingress_ns": ingress, "token_times_ns": times,
                 "server_tok_s": (len(times) - 1) / (times[-1] - times[0]) * 1e9 if len(times) > 1 and times[-1] > times[0]
                 else None}
    return {**exact, "prompt_tokens": usage["prompt_tokens"], "cached_tokens": cached,
            "completion_tokens": usage["completion_tokens"], "ttft_s": first - start,
            "p99_itl_ms": gaps[(99 * len(gaps) - 1) // 100] if gaps else None,
            "elapsed_s": end - start, "decode_span_s": span,
            "decode_tok_s": usage["completion_tokens"] / span if span > 0 else None,
            "finish_reason": finish,
            "output_sha256": hashlib.sha256("".join(text).encode()).hexdigest()}


def validate_prefill(rows, length):
    if any(row["prompt_tokens"] != length or row["cached_tokens"] != 0 for row in rows):
        raise ValueError("prefill exact-length or observed cold-cache contract failed")


def node_context(worker=None):
    """GPU clocks, temperature, power, throttle reasons and MemAvailable, on this node or over ssh on the worker.

    Evidence for reading a verdict (a hot or throttled block), never a gate; a failed probe is recorded as text."""
    command = ["/bin/sh", "-c", "nvidia-smi --query-gpu=" + GPU_QUERY + " --format=csv,noheader,nounits; "
               "awk '/^MemAvailable:/ {print $2}' /proc/meminfo"]
    if worker:
        command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-n", worker, command[-1]]
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=20, check=True).stdout.split("\n")
        values = [v.strip() for v in out[0].split(",")]
        context = dict(zip(GPU_QUERY.split(","), values, strict=True))
        context["memavailable_gib"] = round(int(out[1]) / 1048576, 2)
        return context
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
        return {"unavailable": str(error)[:200]}


def server_start(pid):
    """This boot and the start time of the serving process (rank 0's MainPID, from window.sh): a restart changes it,
    a rerun of the bench on the same server does not. None unless that pid is a running flare process."""
    if not pid or pid <= 0:
        return None
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        if Path(f"/proc/{pid}/comm").read_text().strip() != "flare":
            return None
        return f"{boot}:{int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19])}"
    except (OSError, ValueError, IndexError):
        return None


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
    parser.add_argument("--c1-reps", type=int, default=8,
                        help="decode reps at concurrency 1 (at least --reps): batch 1 is most live traffic")
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--lengths", default="8192,16384,32768,65536,131072")
    parser.add_argument("--concurrency", default="1,2,4,8")
    parser.add_argument("--wide-concurrency", default="",
                        help="decode-only batches above the matrix, every rep (e.g. 16): aggregate throughput "
                             "past the slot cap; no prefill rows")
    parser.add_argument("--decode-tokens", type=int, default=512)
    parser.add_argument("--slot-cap", type=int, required=True)
    parser.add_argument("--sampler", choices=("deepseek", "glm", "both"), default="deepseek")
    parser.add_argument("--warmup", choices=("basic", "full"), default="full",
                        help="full: one cold prompt per length and one decode batch per concurrency first")
    parser.add_argument("--worker", help="ssh target of the worker, for its clocks and memory per cell")
    parser.add_argument("--window", help="the window label (window.sh passes it); default: the output's folder name")
    parser.add_argument("--server-pid", type=int, help="rank 0's MainPID (window.sh passes it), for server_start")
    args = parser.parse_args()
    args.base = args.base.rstrip("/")
    try:
        wide = [int(x) for x in args.wide_concurrency.split(",")] if args.wide_concurrency else []
    except ValueError:
        parser.error("--wide-concurrency takes comma-separated batch sizes")
    if args.reps < 1 or args.decode_tokens < 2 or args.c1_reps < args.reps:
        parser.error("positive reps, --c1-reps at least --reps and decode budget >=2 required")
    if len(set(wide)) != len(wide) or any(c <= max(map(int, args.concurrency.split(","))) for c in wide):
        parser.error("--wide-concurrency takes distinct batch sizes above every --concurrency")
    samplers = list(SAMPLERS) if args.sampler == "both" else [args.sampler]
    vocab = vocabulary(args.tokenizer)
    cap = server_cap(args.base, args.model)
    skipped = 0
    manifest = {"max_model_len": cap, "schema": 1, "engine": "flare", "seed": args.seed, "model": args.model,
                "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
                "temperature": 1.0, "top_p": {name: SAMPLERS[name] for name in samplers},
                "slot_cap": args.slot_cap, "warmup": args.warmup, "tasks": [t for t, _ in TASKS],
                "window": args.window or args.out.resolve().parent.name, "server_start": server_start(args.server_pid),
                "reps": args.reps, "c1_reps": args.c1_reps, "decode_budget": args.decode_tokens,
                "lengths": [int(x) for x in args.lengths.split(",")],
                "concurrency": [int(x) for x in args.concurrency.split(",")],
                **({"wide_concurrency": wide} if wide else {}),  # absent when unused: older receipts match
                "foreign_requests_definition": "flare_http_requests_total delta minus the requests the cell sent",
                "decode_rate_definition": "completion_tokens / (stream_end - first_output); includes first burst",
                "p99_itl_definition": "p99 gap between non-empty SSE chunks (a chunk may carry several tokens)",
                "qualification": "measurement only; no adoption decision"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as output:
        output.write(json.dumps({"manifest": manifest}) + "\n")
        output.flush()

        def body(seed, sampler=samplers[0]):
            return {"model": args.model, "temperature": 1.0, "top_p": SAMPLERS[sampler], "seed": seed,
                    "stream": True, "stream_options": {"include_usage": True}}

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

        def scrape():
            try:
                with urllib.request.urlopen(args.base + "/metrics", timeout=10) as response:
                    return response.read().decode()
            except (OSError, http.client.HTTPException) as error:
                return error

        def total(raw, name):  # an optional counter: None when unreadable, never fatal
            if isinstance(raw, Exception):
                return None
            try:
                return metric_sum(raw, name)
            except ValueError:
                return None

        def metrics(raw):  # optional evidence: a failure is recorded, never fatal to the run
            if isinstance(raw, Exception):
                return {"unavailable": str(raw)}, {}
            try:
                return parse_counters(raw, "flare"), parse_per_position(raw)
            except ValueError as error:  # e.g. no draft counters
                return {"unavailable": str(error)}, {}

        def cell(route, bodies):
            """One cell: context, counters before and after, and the requests nobody in this bench sent."""
            context = {"head": node_context()}
            if args.worker:
                context["worker"] = node_context(args.worker)
            before = scrape()
            rows, wall = batch(route, bodies)
            after = scrape()
            # Generation and token-count requests; /metrics itself is not counted. A reset or unreadable counter
            # leaves contamination unchecked (None), which the gate treats as a failed cell.
            seen = [total(raw, "flare_http_requests_total") for raw in (before, after)]
            foreign = None if None in seen or seen[1] < seen[0] else round(seen[1] - seen[0]) - len(bodies)
            extra = {"context": context, "foreign_requests": foreign}
            if foreign is None:
                extra["foreign_note"] = "flare_http_requests_total unreadable or reset: contamination not checked"
            ns = [total(raw, "flare_speculative_gpu_nanoseconds_total") for raw in (before, after)]
            rounds = [total(raw, "flare_speculative_rounds_total") for raw in (before, after)]
            if None not in ns + rounds and ns[1] >= ns[0] and rounds[1] > rounds[0]:
                extra["gpu_ms_per_round"] = (ns[1] - ns[0]) / (rounds[1] - rounds[0]) / 1e6
            return rows, wall, before, after, extra

        def warm_up():
            item = body(args.seed)
            item.update(prompt=prompt_ids(vocab, 128, [args.seed, "warm"]), max_tokens=8)
            stream(args.base, "/v1/completions", item)
            if args.warmup == "basic":
                return
            for length in map(int, args.lengths.split(",")):  # every prefill shape once, never a measured prompt
                if cap is None or length + 1 <= cap:
                    item = body(args.seed)
                    item.update(prompt=prompt_ids(vocab, length, [args.seed, "warm", length]), max_tokens=1)
                    stream(args.base, "/v1/completions", item)
            for concurrency in [*map(int, args.concurrency.split(",")), *wide]:  # every batch size once
                bodies = []
                for i in range(concurrency):
                    item = body(args.seed + i)
                    item.update(messages=[{"role": "user", "content": f"Warm-up {i}. {TASKS[0][1]}"}], max_tokens=64)
                    bodies.append(item)
                batch("/v1/chat/completions", bodies)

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

        def decode(rep, concurrency):
            for (task, prompt), sampler in itertools.product(TASKS, samplers):
                bodies = []
                for i in range(concurrency):
                    item = body(args.seed + i, sampler)
                    nonce = digest([args.seed, rep, concurrency, task, sampler, i])[:24]
                    item.update(messages=[{"role": "user", "content": f"Session {nonce}. {prompt}"}], max_tokens=args.decode_tokens)
                    bodies.append(item)
                rows, wall, raw_before, raw_after, extra = cell("/v1/chat/completions", bodies)
                (before, before_pos), (after, after_pos) = metrics(raw_before), metrics(raw_after)
                record = {"kind": "decode", "task": task, "sampler": sampler, "rep": rep,
                          "concurrency": concurrency, "slot_cap": args.slot_cap, "wall_s": wall, "requests": rows,
                          "aggregate_tok_s": sum(r["completion_tokens"] for r in rows) / wall,
                          **speculative(before, after), **extra}
                if "unavailable" not in before and "unavailable" not in after and (before_pos or after_pos):
                    try:
                        record["per_position_acceptance"] = per_position_delta(before_pos, after_pos)
                    except ValueError as error:
                        record["per_position_note"] = str(error)
                emit(record)

        warm_up()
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
                    rows, wall, _, _, extra = cell("/v1/completions", bodies)
                    validate_prefill(rows, length)
                    for row in rows:
                        row["prefill_tok_s"] = row["prompt_tokens"] / row["ttft_s"]
                    emit({"kind": "prefill", "rep": rep, "concurrency": concurrency, "length": length,
                          "slot_cap": args.slot_cap, "wall_s": wall, "requests": rows, **extra})
                decode(rep, concurrency)
            for concurrency in wide:
                decode(rep, concurrency)
        if 1 in map(int, args.concurrency.split(",")):  # the extra batch-1 decode reps
            for rep in range(args.reps, args.c1_reps):
                decode(rep, 1)
    if skipped:  # the matrix is incomplete: G4 fails, but every other row is already written
        raise SystemExit(f"{skipped} prefill rows skipped: longer than the server's max_model_len {cap}")


if __name__ == "__main__":
    main()
