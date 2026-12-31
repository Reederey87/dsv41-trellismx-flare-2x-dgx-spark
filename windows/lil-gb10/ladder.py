"""Cold long-context prefill ladder (TODO P2-0 live test: the Flare #1387 deadline path).

One unseen prompt per length at batch 1, in raw token ids from the bench's word list, with max_tokens 1.
Every rung must report exactly its prompt length and zero cached tokens, within a wall-clock deadline (SSE
keepalives can hold a socket open forever, so the socket timeout alone is no bound). One JSON line per rung
with the observed usage; the ladder stops at the first failure and exits 1. A fresh nonce makes every run's
prompts new to the server, so no prefix cache can answer them. It writes a new file only. Run it only inside
a window, with the client gate closed.
"""
import argparse
import hashlib
import itertools
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import prompt_ids, stream, validate_prefill, vocabulary


def timed(function, deadline_s):
    """function() within deadline_s seconds; a daemon thread, so a stuck request cannot hold the exit."""
    box = {}

    def run():
        try:
            box["value"] = function()
        except Exception as error:  # noqa: BLE001 - re-raised in the caller
            box["error"] = error

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(deadline_s)
    if worker.is_alive():
        raise TimeoutError(f"no complete answer within {deadline_s} s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lengths", default="131072,262144,393216,524288")
    parser.add_argument("--nonce", default=str(time.time_ns()), help="makes the prompts unseen (default: now)")
    parser.add_argument("--deadline-s", type=float, default=1200, help="wall-clock limit per rung")
    args = parser.parse_args(argv)
    lengths = [int(x) for x in args.lengths.split(",")]
    if not lengths or lengths[0] <= 0 or any(b <= a for a, b in itertools.pairwise(lengths)):
        parser.error("--lengths is a strictly ascending list of positive token counts")
    if args.deadline_s <= 0:
        parser.error("--deadline-s is positive")
    if args.out.exists():
        parser.error(f"{args.out} exists; every ladder run writes a new file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    vocab = vocabulary(args.tokenizer)
    failed = False
    with args.out.open("x") as out:
        for length in lengths:
            prompt = prompt_ids(vocab, length, ["ladder", args.nonce, length])
            body = {"model": args.model, "prompt": prompt, "max_tokens": 1, "temperature": 0, "stream": True,
                    "stream_options": {"include_usage": True}}
            row = {"kind": "ladder", "length": length, "nonce": args.nonce,
                   "input_sha256": hashlib.sha256(json.dumps(prompt).encode()).hexdigest()}
            try:
                result = timed(lambda body=body: stream(args.base.rstrip("/"), "/v1/completions", body),
                               args.deadline_s)
                row.update({k: result[k] for k in ("prompt_tokens", "cached_tokens", "finish_reason")})
                validate_prefill([result], length)
                row.update(passed=True, ttft_s=round(result["ttft_s"], 3),
                           prefill_tok_s=round(length / result["ttft_s"], 1))
            except Exception as error:  # noqa: BLE001 - a failed rung is the receipt
                row.update(passed=False, error=repr(error)[:500])
                failed = True
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(json.dumps(row), flush=True)
            if failed:
                break
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
