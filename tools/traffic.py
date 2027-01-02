"""What the real traffic looked like, from the metrics the supervisor saved (TODO P0-9). Stdlib only, read-only.

  uv run tools/traffic.py WINDOW_FOLDER... | FILE.prom...

A window folder holds a copy of the counters every 5 minutes, and the last scrape. They are ordered by the server's own start
time and processor time, and the traffic is the sum of the steps from one to the next; each server start counts from zero.
Steps between a bench-begin and the next bench-end copy are left out. A bench with no end copy cannot be taken out, so its
window is skipped with a note. A plain .prom file is read as it is.
"""

from __future__ import annotations

import argparse
import gzip
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "windows" / "lil-gb10"))
from spec_metrics import LABEL_PAIR, SAMPLE, metric_sum

SUMS = {"requests": "flare_request_prompt_tokens_count", "prompt": "flare_request_prompt_tokens_sum",
        "output": "flare_request_generated_tokens_sum", "looked_up": "flare_cache_lookup_tokens_total",
        "reused": "flare_cache_reused_tokens_total", "ttft_s": "flare_time_to_first_token_seconds_sum",
        "decode_s": "flare_request_decode_seconds_sum",
        "e2e_s": "flare_request_e2e_seconds_sum", "accepted": "flare_accepted_draft_tokens_total",
        "drafts": "flare_draft_request_rounds_total", "rounds": "flare_speculative_rounds_total",
        "evictions": "flare_snapshot_evictions_total", "restored": "flare_host_cache_reused_tokens_total",
        "failed": "flare_requests_failed_total"}
BENCH = re.compile(r"\d{8}T\d{6}Z-bench-(begin|end)\.prom\.gz")


def read(path: Path) -> str:
    return gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz" else path.read_text()


def totals(raw: str) -> dict[str, float]:
    out = {key: metric_sum(raw, name) or 0.0 for key, name in SUMS.items()}
    out["rounds_batch1"] = 0.0
    for line in raw.splitlines():
        match = SAMPLE.fullmatch(line.strip())
        if match and match[1] == SUMS["rounds"] and dict(LABEL_PAIR.findall(line)).get("batch") == "1":
            out["rounds_batch1"] += float(match[2])
    return out


def window_totals(folder: Path) -> dict[str, float]:
    last = folder / "metrics-last.prom"
    if not last.is_file():
        raise ValueError("no metrics-last.prom")
    samples = []
    for copy in [*(folder / "metrics").glob("*.prom.gz"), last]:
        raw = read(copy)
        start, used = metric_sum(raw, "process_start_time_seconds"), metric_sum(raw, "process_cpu_seconds_total")
        if start is None or used is None:
            raise ValueError(f"{copy.name} does not say which server start it belongs to")
        now = totals(raw)
        samples.append((start, used, now["requests"], copy.name, now))
    result = before = dict.fromkeys(totals(""), 0.0)
    begin = server = None
    for start, _, _, name, now in sorted(samples, key=lambda sample: sample[:4]):
        if begin and start != server:
            raise ValueError(f"the server restarted during the bench that began at {begin}")
        if begin is None:
            result = {k: v + now[k] - (before[k] if start == server else 0.0) for k, v in result.items()}
        before, server = now, start
        mark = BENCH.fullmatch(name)
        if mark and mark[1] == "begin":
            if begin:
                raise ValueError(f"the bench that began at {begin} has no end copy")
            begin = name[:16]
        elif mark:
            if not begin:
                raise ValueError(f"{name} has no begin copy")
            begin = None
    if begin:
        raise ValueError(f"the bench that began at {begin} has no end copy")
    return result


def row(name: str, t: dict[str, float]) -> str:
    n = t["requests"]
    if n <= 0:
        return f"| {name} | 0 | | | | | | | | | | |"
    share = (lambda a, b: f"{100 * a / b:.1f}%" if b > 0 else "-")
    return (f"| {name} | {n:.0f} | {t['prompt'] / n / 1000:.0f}K | {share(t['reused'], t['looked_up'])} | {t['output'] / n:.0f} "
            f"| {t['ttft_s'] / n:.2f} s | {t['decode_s'] / n:.1f} s ({share(t['decode_s'], t['e2e_s'])}) "
            f"| {1 + t['accepted'] / t['drafts'] if t['drafts'] else float('nan'):.2f} | {share(t['rounds_batch1'], t['rounds'])} "
            f"| {t['evictions']:.0f} | {t['restored'] / 1000:.0f}K | {t['failed']:.0f} |")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    print("| Window | Requests | Mean prompt | Reused | Mean output | Mean TTFT | Mean decode (share) | Acceptance length "
          "| Rounds at batch 1 | Snapshot evictions | From disk | Failed |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    everything: dict[str, float] = {}
    skipped = 0
    for path in args.paths:
        try:
            t = window_totals(path) if path.is_dir() else totals(read(path))
        except (OSError, ValueError) as error:
            print(f"{path.name}: skipped, {error}", file=sys.stderr)
            skipped += 1
            continue
        print(row(path.name, t))
        everything = {k: everything.get(k, 0.0) + v for k, v in t.items()}
    if len(args.paths) - skipped > 1:
        print(row("all", everything))
    return 1 if skipped else 0


if __name__ == "__main__":
    raise SystemExit(main())
