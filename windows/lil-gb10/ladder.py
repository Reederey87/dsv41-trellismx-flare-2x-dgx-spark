"""Cold long-context prefill ladder (TODO P2-0 live test: the Flare #1387 deadline path).

One unseen prompt per length at batch 1, in raw token ids from the bench's word list, with max_tokens 1.
Every rung must report exactly its prompt length and zero cached tokens. One JSON line per rung; the ladder
stops at the first failure and exits 1. A fresh nonce makes every run's prompts new to the server, so no
prefix cache can answer them. Run it only inside a window, with the client gate closed.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import prompt_ids, stream, validate_prefill, vocabulary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lengths", default="131072,262144,393216,524288")
    parser.add_argument("--nonce", default=str(time.time_ns()), help="makes the prompts unseen (default: now)")
    args = parser.parse_args(argv)
    lengths = [int(x) for x in args.lengths.split(",")]
    if not lengths or any(n <= 0 for n in lengths) or lengths != sorted(lengths):
        parser.error("--lengths is an ascending list of positive token counts")
    vocab = vocabulary(args.tokenizer)
    failed = False
    with args.out.open("a") as out:
        for length in lengths:
            body = {"model": args.model, "prompt": prompt_ids(vocab, length, ["ladder", args.nonce, length]),
                    "max_tokens": 1, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
            row = {"kind": "ladder", "length": length, "nonce": args.nonce}
            try:
                result = stream(args.base.rstrip("/"), "/v1/completions", body)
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
