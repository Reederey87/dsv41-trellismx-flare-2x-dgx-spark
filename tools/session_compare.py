"""Session bench receipts side by side (TODO P0-8): one column per block, and B against A. Stdlib only.

  uv run tools/session_compare.py A1=sessions-a1.jsonl B1=sessions-b1.jsonl B2=... A2=...

Names start with the arm's letter. The change column is the mean of the B blocks against the mean of the A blocks,
and "spread" is the widest gap between two blocks of the same arm: a change inside the spread is noise. With only A
blocks the spread alone is shown (an A/A run). It prints evidence; the window's gate plan holds the rule.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

SETTINGS = ("schema", "seed", "model", "parts", "reps", "decode_tokens", "scale", "fixed_salt")


def scores(path: Path) -> tuple[dict, dict[str, float]]:
    """The settings of one receipt and its numbers."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or rows[-1].get("kind") != "end":
        raise ValueError(f"{path}: the bench did not finish")
    settings = {key: rows[0]["manifest"].get(key) for key in SETTINGS}
    out: dict[str, float] = {}

    def put(name, values):
        values = [v for v in values if v is not None]
        if values:
            out[name] = statistics.mean(values)

    kind = {k: [r for r in rows if r.get("kind") == k] for k in ("warm", "stall", "return", "level")}
    for depth in dict.fromkeys(r["depth"] for r in kind["warm"]):
        cold = [r for r in kind["warm"] if r["depth"] == depth and r["turn"] == 0]
        later = [r for r in kind["warm"] if r["depth"] == depth and r["turn"] > 0]
        put(f"cold {depth}: TTFT s", [r["ttft_s"] for r in cold])
        put(f"warm {depth}: TTFT s", [r["ttft_s"] for r in later])
        put(f"warm {depth}: reused %", [100 * r["cached_tokens"] / r["prompt_tokens"] for r in later])
        put(f"warm {depth}: decode tok/s", [r["server_tok_s"] for r in later])
    put("warm, all sizes: decode tok/s", [r["server_tok_s"] for r in kind["warm"] if r["turn"] > 0])
    if not all(r["covered"] for r in kind["stall"]):
        raise ValueError(f"{path}: a live stream did not last as long as the cold prompt")
    put("stall: pause p50 ms while a cold 128K prompt is read", [r["during"]["p50_ms"] for r in kind["stall"]])
    put("stall: longest pause ms, mean of the repeats", [r["during"]["max_ms"] for r in kind["stall"]])
    put("stall: cold TTFT s", [r["cold"]["ttft_s"] for r in kind["stall"]])
    for level in dict.fromkeys(r["level"] for r in kind["return"]):
        back = [r for r in kind["return"] if r["level"] == level]
        put(f"return at {level:.0%} full: reused %", [100 * sum(r["cached_tokens"] for r in back)
                                                       / sum(r["prompt_tokens"] for r in back)])
        put(f"return at {level:.0%} full: sessions kept", [sum(r["kept"] for r in back)])
        put(f"return at {level:.0%} full: TTFT s", [r["ttft_s"] for r in back])
    for r in kind["level"]:
        put(f"snapshot evictions while filling to {r['level']:.0%}", [r["counters"]["flare_snapshot_evictions_total"]])
    return settings, out


def main(argv: list[str]) -> int:
    blocks, settings = {}, {}
    for item in argv:
        name, _, path = item.partition("=")
        if name[:1] not in ("A", "B") or not path or name in blocks:
            raise SystemExit(__doc__)
        settings[name], blocks[name] = scores(Path(path))
    if not blocks:
        raise SystemExit(__doc__)
    if any(s != next(iter(settings.values())) for s in settings.values()):
        raise ValueError(f"the blocks ran with different settings: {settings}")
    arms = {arm: [b for n, b in blocks.items() if n[0] == arm] for arm in "AB"}
    print("| Measure | " + " | ".join(blocks) + " | B vs A | spread |\n|---|" + "---|" * (len(blocks) + 2))
    for key in dict.fromkeys(k for b in blocks.values() for k in b):
        cells = [f"{b[key]:.2f}" if key in b else "-" for b in blocks.values()]
        values = {arm: [b[key] for b in group if key in b] for arm, group in arms.items()}
        percent = "%" in key.split(":")[-1] or "kept" in key or "evictions" in key  # differences, not ratios

        def gap(a, b, percent=percent):
            return f"{b - a:+.2f}" if percent else f"{100 * (b / a - 1):+.1f}%" if a else "-"
        change = gap(statistics.mean(values["A"]), statistics.mean(values["B"])) if values["A"] and values["B"] else "-"
        spreads = [(max(v) - min(v)) if percent else 100 * (max(v) / min(v) - 1)
                   for v in values.values() if len(v) > 1 and (percent or min(v) > 0)]
        spread = (f"{max(spreads):.2f}" if percent else f"{max(spreads):.1f}%") if spreads else "-"
        print(f"| {key} | " + " | ".join(cells) + f" | {change} | {spread} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
