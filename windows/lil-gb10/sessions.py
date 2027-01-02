"""Session bench for a Flare server (TODO P0-8): prompts like our real ones, which the speed matrix never sends.

Real traffic is long agent sessions: about 200-300K prompt tokens per request, 97% of them reused. bench.py decodes from
prompts of about 100 tokens with no reuse, so it cannot judge a change to the prefix cache. Three parts:

  warm    sessions of 32K, 128K and 195K tokens: one cold turn, then five warm turns (4K new tokens each), decoded
          at concurrency 1. Time to first token, reused tokens and decode speed on a long prompt.
  stall   a live stream on a 32K session while a cold 128K prompt arrives: the pauses the stream sees.
  fill    sessions of about 128K (three turns each) until their prompts add up to 60, 100 and 140% of the cache size the
          server reports. At each level some earlier sessions return with one short turn: how much was still there.

Every reply in the history is fixed text, never the model's own, so the prompts are the same in every run and every
arm (vLLM's and speedbench's multi-turn benches do the same). Each session has a fresh cache_salt, so nothing is
served from an earlier run, a disk store included; --salt fixes it for a restore test. The text is ordinary
English built from a fixed word list. The cache is emptied before each part (POST /v1/cache/reset), so run it with the
client gate closed (window.sh sessions does). It collects evidence; it does not decide anything.
"""
import argparse
import itertools
import json
import random
import signal
import statistics
import threading
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from bench import digest, node_context, server_start, stream
from spec_metrics import metric_sum

CHARS_PER_TOKEN = 4.6  # measured on this text with the pinned tokenizer; sizes are targets, usage is what is reported
NEW_TOKENS = 4096       # one tool result
LIMIT_S = 5400          # the whole bench takes about 25 minutes; a stream that never ends must not hold the gate closed
DECODE_TOKENS = 384     # of each warm turn
DEPTHS = {"32k": 32768, "128k": 131072, "195k": 195000}
FILL_LEVELS = (0.6, 1.0, 1.4)
RETURNS = {0.6: 3, 1.0: 3, 1.4: 8}  # sessions that come back at each level
ROUND_NS = 1_000_000    # Flare stamps each token on its own: stamps closer than 1 ms belong to one round (rounds take 30+ ms)
HIT = 0.9               # a returning session counts as kept when this share of its earlier prompt was reused
COUNTERS = ("flare_snapshot_evictions_total", "flare_cache_reused_tokens_total", "flare_cache_lookup_tokens_total",
            "flare_requests_failed_total", "flare_host_cache_restores_total", "flare_host_cache_reused_tokens_total",
            "flare_host_cache_stored_total", "flare_host_cache_store_failed_total")

WHO = ("The harbour crew", "A night clerk", "The survey team", "One of the drivers", "The workshop lead", "Her assistant",
       "The second engineer", "A visiting inspector", "The warehouse manager", "The radio operator", "An older pilot",
       "The records office")
DID = ("logged", "checked", "moved", "repaired", "counted", "signed for", "returned", "measured", "cleaned", "photographed",
       "weighed", "relabelled")
WHAT = ("two pallets of copper wire", "the spare pump", "a crate of glass bottles", "the tide tables", "nine boxes of bolts",
        "the old diesel generator", "a roll of canvas", "the morning post", "three drums of oil", "the broken winch",
        "a set of brass valves", "the customs forms")
WHERE = ("near the north shed", "at the east gate", "behind the boiler room", "on the lower quay", "in the drying loft",
         "beside the weighbridge", "under the crane", "by the signal hut", "in the side office", "along the sea wall",
         "at the ferry ramp", "outside the canteen")
WHEN = ("before the rain came in", "while the tide was turning", "after the last truck left", "during the noon break",
        "as the fog lifted", "an hour later than planned", "just ahead of the audit", "when the power was back",
        "without telling anyone", "for the second time that week", "on the harbourmaster's orders", "in good time")
ASK = ("Using the log above, write a clear report of about 600 words: what happened, in which order, and what "
       "should be checked next.")
LONG_ASK = ("Using the log above, write a very detailed report of at least 3000 words. Cover every part of the site in "
            "turn and explain what should be checked next and why.")
SHORT_ASK = "In one sentence, what was moved last?"


def text(tokens, *identity):
    """Ordinary English of about `tokens` tokens; the same identity always gives the same text."""
    rng = random.Random(digest(list(identity)))
    size, out, length = int(tokens * CHARS_PER_TOKEN), [], 0
    while length < size:
        line = (f"{rng.randrange(24):02d}:{rng.randrange(60):02d} {rng.choice(WHO)} {rng.choice(DID)} {rng.choice(WHAT)} "
                f"{rng.choice(WHERE)} {rng.choice(WHEN)}.")
        out.append(line)
        length += len(line) + 1
    return "\n".join(out)


class Session:
    """One conversation with fixed replies. Each turn adds a fixed reply and a new tool result to the last prompt."""

    def __init__(self, seed, salt, name, tokens):
        self.seed, self.name, self.turns, self.tokens = seed, name, 0, 0  # tokens: of the last prompt sent
        self.salt = digest([salt, name])
        self.messages = [{"role": "user", "content": f"Site log {name}.\n{text(tokens, seed, name, 0)}\n\n{ASK}"}]

    def next_turn(self, tokens=NEW_TOKENS, ask=ASK):
        self.turns += 1
        n = self.turns
        self.messages.append({"role": "assistant", "content": f"Noted. {text(200, self.seed, self.name, 'reply', n)}"})
        self.messages.append({"role": "user", "content": f"More of the log:\n{text(tokens, self.seed, self.name, n)}\n\n{ask}"})

    def body(self, model, max_tokens):
        return {"model": model, "messages": self.messages, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 1.0,
                "seed": self.seed, "cache_salt": self.salt, "stream": True, "stream_options": {"include_usage": True},
                "return_token_ids": True, "return_token_timestamps": True}


def pauses(times_ns, start=None, end=None):
    """Gaps between rounds in ms, for the gaps that touch [start, end]; a round is timed by its first token."""
    times = sorted(times_ns)
    moments = times[:1] + [b for a, b in itertools.pairwise(times) if b - a > ROUND_NS]
    gaps = [(b - a) / 1e6 for a, b in itertools.pairwise(moments)
            if (start is None or b > start) and (end is None or a < end)]
    if not gaps:
        return None
    gaps.sort()
    return {"rounds": len(gaps), "p50_ms": statistics.median(gaps), "p99_ms": gaps[(99 * len(gaps) - 1) // 100],
            "max_ms": gaps[-1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--salt", help="fixed cache salt (a restore test); default: a fresh one per run")
    parser.add_argument("--parts", default="warm,stall,fill")
    parser.add_argument("--reps", type=int, default=2, help="sessions per size (warm) and repeats (stall)")
    parser.add_argument("--scale", type=float, default=1.0, help="scale every prompt size (tests)")
    parser.add_argument("--worker")
    parser.add_argument("--window")
    parser.add_argument("--server-pid", type=int)
    args = parser.parse_args()
    args.base = args.base.rstrip("/")
    parts = args.parts.split(",")
    if not set(parts) <= {"warm", "stall", "fill"} or args.reps < 1 or args.scale <= 0:
        parser.error("--parts takes warm, stall and fill; --reps and --scale must be positive")
    salt = args.salt or uuid.uuid4().hex

    def scrape():
        with urllib.request.urlopen(args.base + "/metrics", timeout=10) as response:
            return response.read().decode()

    def counters(raw):
        return {name: metric_sum(raw, name) for name in COUNTERS}

    def size(tokens):
        return max(8, int(tokens * args.scale))

    def send(session, max_tokens):
        return checked(stream(args.base, "/v1/chat/completions", session.body(args.model, max_tokens)))

    def checked(row):
        if not row["prompt_tokens"] or not row.get("ingress_ns") or len(row.get("token_times_ns", [])) != row["completion_tokens"]:
            raise SystemExit("an answer without its prompt size, arrival time or a time for every token")
        return row

    def empty_cache():
        if metric_sum(scrape(), "process_start_time_seconds") != started:
            raise SystemExit("the server restarted during the bench")  # never empty another server's cache
        request = urllib.request.Request(args.base + "/v1/cache/reset", b"{}", {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)

    raw = scrape()
    pool, started = metric_sum(raw, "flare_total_kv_tokens"), metric_sum(raw, "process_start_time_seconds")
    if not pool or not started:
        raise SystemExit("the server does not report flare_total_kv_tokens and process_start_time_seconds")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as output:
        def emit(row):
            output.write(json.dumps(row) + "\n")
            output.flush()
            print(json.dumps({k: v for k, v in row.items() if k != "context"}), flush=True)

        emit({"manifest": {"schema": 1, "bench": "sessions", "seed": args.seed, "model": args.model, "parts": parts,
                           "reps": args.reps, "decode_tokens": DECODE_TOKENS, "scale": args.scale,
                           "fixed_salt": args.salt is not None, "pool_tokens": pool,
                           "window": args.window or args.out.resolve().parent.name,
                           "server_start": server_start(args.server_pid)}})
        first = scrape()

        def warm():
            for rep in range(args.reps):
                for label, tokens in DEPTHS.items():
                    session = Session(args.seed, salt, f"warm-{label}-{rep}", size(tokens))
                    row = send(session, 1)
                    row.pop("token_times_ns")
                    emit({"kind": "warm", "depth": label, "rep": rep, "turn": 0, **row})
                    for turn in range(1, 6):
                        session.next_turn(size(NEW_TOKENS))
                        row = send(session, DECODE_TOKENS)
                        row["pauses"] = pauses(row.pop("token_times_ns"))
                        emit({"kind": "warm", "depth": label, "rep": rep, "turn": turn, **row})

        def stall():
            for rep in range(args.reps):
                live = Session(args.seed, salt, f"stall-live-{rep}", size(DEPTHS["32k"]))
                send(live, 1)
                live.next_turn(size(NEW_TOKENS), LONG_ASK)
                cold = Session(args.seed, salt, f"stall-cold-{rep}", size(DEPTHS["128k"]))
                started = threading.Event()
                body = live.body(args.model, 2048)
                with ThreadPoolExecutor(max_workers=1) as pool_:
                    future = pool_.submit(stream, args.base, "/v1/chat/completions", body, started.set)
                    while not started.wait(0.1):  # a stream that fails before its first token must not hang the bench
                        if future.done():
                            break
                    wait([future], timeout=3 * min(args.scale, 1))
                    if future.done():
                        checked(future.result())  # raises what went wrong, before the cold prompt is sent
                    other = send(cold, 1)
                    row = checked(future.result())
                times, began, ended = row.pop("token_times_ns"), other["ingress_ns"], other.pop("token_times_ns")[0]
                covered = times[0] < began and times[-1] >= ended  # the stream ran before and outlived the cold prompt
                emit({"kind": "stall", "rep": rep, "live": row, "cold": other, "covered": covered,
                      "before": pauses([t for t in times if t <= began]), "during": pauses(times, began, ended)})

        def fill():
            sent, sessions, returned = 0, [], set()
            for level in FILL_LEVELS:
                before = counters(scrape())
                while sent < level * pool:
                    session = Session(args.seed, salt, f"fill-{len(sessions)}", size(DEPTHS["128k"] - 2 * NEW_TOKENS))
                    row = send(session, 1)
                    for _ in range(2):
                        session.next_turn(size(NEW_TOKENS))
                        row = send(session, 1)
                    session.tokens = row["prompt_tokens"]
                    sent += session.tokens
                    sessions.append(session)
                    emit({"kind": "fill", "level": level, "session": session.name, "sent_tokens": sent,
                          "ttft_s": row["ttft_s"], "prompt_tokens": row["prompt_tokens"], "cached_tokens": row["cached_tokens"]})
                # Evenly spread over the sessions that have not come back yet, newest first: one that was evicted
                # is read again in full, which pushes out the oldest, so the newest must be asked first.
                waiting = [i for i in range(len(sessions)) if i not in returned]
                n = min(RETURNS[level], len(waiting))
                picks = sorted({waiting[round(k * (len(waiting) - 1) / max(1, n - 1))] for k in range(n)}, reverse=True)
                for i in picks:
                    returned.add(i)
                    sessions[i].next_turn(size(64), SHORT_ASK)
                    row = send(sessions[i], 1)
                    row.pop("token_times_ns")
                    emit({"kind": "return", "level": level, "session": sessions[i].name, "age": len(sessions) - 1 - i,
                          "reused": row["cached_tokens"] / row["prompt_tokens"],
                          "kept": row["cached_tokens"] >= HIT * sessions[i].tokens, **row})
                after = counters(scrape())
                emit({"kind": "level", "level": level, "sessions": len(sessions), "sent_tokens": sent,
                      "counters": {k: None if None in (before[k], after[k]) else after[k] - before[k] for k in COUNTERS}})

        for part in parts:
            context = {"head": node_context(), **({"worker": node_context(args.worker)} if args.worker else {})}
            emit({"kind": "context", "part": part, "cache_reset": empty_cache(), "context": context})
            {"warm": warm, "stall": stall, "fill": fill}[part]()
        last = counters(scrape())
        start = counters(first)
        if last["flare_requests_failed_total"] != start["flare_requests_failed_total"]:
            raise SystemExit("the server counted failed requests during the bench")  # no end row: the receipt does not count
        emit({"kind": "end", "counters": {k: None if None in (start[k], last[k]) else last[k] - start[k] for k in COUNTERS}})


if __name__ == "__main__":
    signal.alarm(LIMIT_S)
    main()
