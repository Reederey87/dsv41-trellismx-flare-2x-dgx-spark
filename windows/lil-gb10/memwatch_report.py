"""Summarise the memory watchdog's receipts per window and node (TODO P1-13b). Stdlib only.

Reads memory-<rank>.jsonl (and its rotated memory-<rank>.jsonl.1) in each window folder given and
prints one line per window and node: written lines, "would_fire" lines (the fall-rate rule in
shadow mode), worker would_fire lines the head forwarded, warnings, breaches, the lowest available
memory, the lowest raw MemAvailable, and the swap-out delta (pswpout pages, reset-aware). --json
prints the same as JSON. This is the review evidence for RATE_MODE=enforce: 24 h of production with
zero would_fire lines and a swap-out delta under 256 pages per window.
"""
import argparse
import json
import sys
from pathlib import Path


def summarise(lines):
    out = {"lines": 0, "would_fire": 0, "worker_would_fire": 0, "warn": 0, "breach": 0, "breaches": [],
           "lowest_gib": None, "lowest_memavailable_gib": None, "pswpout_delta": None, "first": None, "last": None,
           "unreadable": 0}
    base = previous = None
    swapped = 0
    for raw in lines:
        try:
            record = json.loads(raw)
        except ValueError:
            out["unreadable"] += 1
            continue
        if not isinstance(record, dict):
            out["unreadable"] += 1
            continue
        out["lines"] += 1
        out["first"] = out["first"] or record.get("time")
        out["last"] = record.get("time") or out["last"]
        out["would_fire"] += bool(record.get("would_fire"))
        fired = record.get("worker_would_fire")
        out["worker_would_fire"] += fired if isinstance(fired, int) else 0
        out["warn"] += bool(record.get("warn"))
        if record.get("breach"):
            out["breach"] += 1
            out["breaches"].append({"time": record.get("time"), "reason": record["breach"]})
        for key, field in (("lowest_gib", "avail_gib"), ("lowest_gib", "lowest_gib"),
                           ("lowest_memavailable_gib", "memavailable_gib")):
            value = record.get(field)
            if isinstance(value, (int, float)):
                out[key] = value if out[key] is None else min(out[key], value)
        pages = record.get("pswpout")
        if isinstance(pages, int):
            if base is None:
                base = pages
            elif pages < previous:  # a counter reset (reboot): keep what was counted so far
                swapped += previous - base
                base = pages
            previous = pages
    if base is not None:
        out["pswpout_delta"] = swapped + previous - base
    return out


def receipts(folder, rank):
    """The lines of memory-<rank>.jsonl in time order, the rotated file first; streamed, never held whole."""
    for name in (f"memory-{rank}.jsonl.1", f"memory-{rank}.jsonl"):
        path = Path(folder) / name
        if path.exists():
            with path.open(errors="replace") as handle:
                yield from handle


def report(folders):
    rows = []
    for folder in folders:
        for rank in (0, 1):
            summary = summarise(receipts(folder, rank))
            if summary["lines"] or summary["unreadable"]:
                rows.append({"window": Path(folder).name, "rank": rank, **summary})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", help="window folders holding memory-<rank>.jsonl")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    rows = report(args.folders)
    if args.json:
        print(json.dumps(rows, indent=1))
        return 0
    for row in rows:
        print(f"{row['window']} rank{row['rank']} lines={row['lines']} would_fire={row['would_fire']}"
              f" worker_would_fire={row['worker_would_fire']} breach={row['breach']} warn={row['warn']}"
              f" lowest_gib={row['lowest_gib']} lowest_memavailable_gib={row['lowest_memavailable_gib']}"
              f" pswpout_delta={row['pswpout_delta']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
