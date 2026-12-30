"""Reproducible speed gate for A/B windows (TODO P1-2). Stdlib only; runs on the Mac over copied bench receipts.

  uv run tools/speed_gate.py spec --out WINDOW/gate-spec.json      # before the restart; prints the spec's sha256
  uv run tools/speed_gate.py verdict --spec WINDOW/gate-spec.json --expect-sha256 SHA \\
      A1=bench-a1.jsonl B1=bench-b1.jsonl B2=bench-b2.jsonl A2=bench-a2.jsonl [--json OUT] [--inject decode=-0.03]

Design (pre-registered in the spec, never tuned on the data it judges):
- Each bench file is one restart block of one arm (A = control, B = treatment), run in the order A B B A, so a
  linear drift over the session cancels in the pairs (A1, B1) and (A2, B2).
- A cell is one row of the matrix (prefill length x concurrency; decode task x sampler x concurrency). Its value
  in a block is the mean over that block's reps of the per-request mean (prefill tok/s, decode tok/s) or of the
  acceptance length 1 + accepted/drafts from that cell's own counter deltas.
- An endpoint's block score is the weighted geometric mean of its cells (weights frozen in the spec). The effect
  is the mean over n pairs of d = log(B score / A score), reported as a percentage.
- Noise is defined, not guessed from two pairs: noise_pct in the spec is the standard deviation of one block's
  score between restarts of the same recipe (sigma), measured on earlier receipts and replaced by each A/A
  calibration. A resampled interval over two pairs was far too narrow (an injected 3% loss passed), so the
  standard error is sqrt(max(2 sigma^2, s^2) / n), s the observed spread of the pair differences: the larger
  of the registered noise and what this session shows. The one-sided bounds are effect -/+ t * se, t the
  Student quantile at 1 - alpha with the degrees of freedom of whichever noise was used (noise_df blocks - 1 for
  the registered one, n - 1 for the session's), as arXiv 2610.23700 recommends for n <= 3 instead of a bootstrap.
- Verdict per endpoint, against its maximum tolerated regression m (never tighter than 0.5%):
    PASS          lower bound > -m      (non-inferior)
    REGRESSION    upper bound < -m      (a robust regression)
    INCONCLUSIVE  anything else, a missing metric, a failed cell, or fewer blocks than the spec asks for.
  Overall: ADOPT-OK only when every gated endpoint passes; REVERT on any regression; else INCONCLUSIVE,
  which blocks adoption.
- A cell with any foreign request (flare_http_requests_total moved by more than the bench sent) fails, and so
  does its endpoint. Per-cell figures, strata and context are reported but never pooled into the verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_SPEC = {
    "schema": 1,
    "design": "ABBA, one restart per block; pairs (A1,B1) and (A2,B2)",
    "min_blocks_per_arm": 2,
    "alpha": 0.10,
    "noise_df": 5,
    # Block-to-block standard deviation of the score, same recipe, between restarts: six full receipts of the
    # LIL 2.65 recipe on Flare v0.7.11, 12-26 and 12-27 (200-token decode, 3 reps). Replace with the A/A
    # calibration of the next window before freezing its spec.
    "endpoints": {
        "prefill": {"metric": "prefill_tok_s", "margin_pct": 2.0, "noise_pct": 1.1, "gated": True},
        "decode": {"metric": "decode_tok_s", "margin_pct": 3.0, "noise_pct": 1.4, "gated": True},
        "acceptance": {"metric": "acceptance_length", "margin_pct": 3.0, "noise_pct": 1.9, "gated": True},
    },
    # Real traffic (TODO "Live counters, 12-29"): 95% of speculative programs run at batch 1, so concurrency is
    # weighted toward 1; every length and task counts the same.
    "weights": {"concurrency": {"1": 0.55, "2": 0.2, "4": 0.15, "8": 0.1}},
    "strata": ["code", "prose", "structured"],
    "stratum_gates": [],
    "rationale": {
        "decode": "3%: the largest per-request decode loss an agent user would not notice in a session; the TODO's "
                  "injected-regression test uses the same size, so a 3% loss can never pass",
        "prefill": "2%: cold prefill is rare in agent traffic (97.8% prefix reuse) but sets time to first token for "
                   "a new session; 2% of a 128K prefill is under half a second",
        "acceptance": "3%: at batch 1 decode speed moves about in proportion to acceptance length, so the decode "
                      "bound applies",
        "floor": "no margin is tighter than 0.5%, the boot-to-boot floor",
        "alpha": "one-sided 90%: with ABBA and the registered noise an unchanged arm passes, and a loss at the "
                 "margin cannot; a tighter alpha leaves acceptance inconclusive without more blocks",
    },
}


# One-sided Student t quantiles at 0.90 and 0.95 for 1-10 degrees of freedom; the normal quantile beyond.
T_QUANTILE = {0.10: (3.078, 1.886, 1.638, 1.533, 1.476, 1.440, 1.415, 1.397, 1.383, 1.372),
              0.05: (6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812)}


def t_quantile(alpha: float, df: int) -> float:
    if df <= len(T_QUANTILE[alpha]):
        return T_QUANTILE[alpha][df - 1]
    return statistics.NormalDist().inv_cdf(1 - alpha)


def canonical(spec: dict) -> bytes:
    return json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()


def spec_digest(spec: dict) -> str:
    return hashlib.sha256(canonical(spec)).hexdigest()


def check_spec(spec: dict) -> None:
    for name, endpoint in spec["endpoints"].items():
        if endpoint["margin_pct"] < 0.5:
            raise ValueError(f"{name}: a margin under 0.5% is tighter than the boot-to-boot floor")
        if not endpoint.get("noise_pct", 0) > 0:
            raise ValueError(f"{name}: the spec must register the block-to-block noise (noise_pct)")
    if spec["min_blocks_per_arm"] < 2:
        raise ValueError("an ABBA gate needs at least two blocks per arm")
    if spec["alpha"] not in T_QUANTILE or spec["noise_df"] < 1:
        raise ValueError("alpha must be 0.10 or 0.05, and noise_df at least 1")


# --- reading receipts ---------------------------------------------------------------------------------

def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def cell_values(path: Path) -> tuple[dict, dict, list]:
    """One bench file -> ({endpoint: {cell: [value per rep]}}, {cell: context}, [failed cells])."""
    out: dict = defaultdict(lambda: defaultdict(list))
    context: dict = {}
    failed = []
    for line in path.read_text().splitlines():
        record = json.loads(line)
        kind = record.get("kind")
        if kind not in ("prefill", "decode") or record.get("skipped"):
            continue
        conc = record["concurrency"]
        if kind == "prefill":
            cell = f"prefill|L{record['length']}|C{conc}"
        else:  # receipts before the sampler field used top_p 0.95
            cell = f"decode|{record['task']}|{record.get('sampler', 'glm')}|C{conc}"
        if record.get("foreign_requests"):
            failed.append(f"{cell} rep {record.get('rep')}: {record['foreign_requests']} foreign request(s)")
        context.setdefault(cell, record.get("context"))
        requests = record.get("requests") or []
        if kind == "prefill":
            out["prefill"][cell].append(mean(r.get("prefill_tok_s") for r in requests))
        else:
            out["decode"][cell].append(mean(r.get("decode_tok_s") for r in requests))
            out["acceptance"][cell].append(record.get("acceptance_length"))
    return out, context, failed


def weight(spec: dict, cell: str) -> float:
    return float(spec["weights"]["concurrency"].get(cell.rsplit("|C", 1)[-1], 1.0))


def block_score(spec: dict, cells: dict) -> float | None:
    """Weighted geometric mean over cells of the mean over reps."""
    total = acc = 0.0
    for cell, reps in sorted(cells.items()):
        value = mean(reps)
        if value is None or value <= 0:
            return None
        w = weight(spec, cell)
        total += w
        acc += w * math.log(value)
    return math.exp(acc / total) if total else None


# --- the verdict --------------------------------------------------------------------------------------

def pairs_of(blocks: list[tuple[str, str]]) -> list[tuple[int, int]]:
    """Order-preserving pairs of the i-th A with the i-th B (ABBA -> (A1,B1), (A2,B2))."""
    a = [i for i, (arm, _) in enumerate(blocks) if arm == "A"]
    b = [i for i, (arm, _) in enumerate(blocks) if arm == "B"]
    return list(zip(a, b, strict=False))


def endpoint_verdict(spec, name, per_block, pair_index):
    endpoint = spec["endpoints"][name]
    margin = endpoint["margin_pct"] / 100
    cells = [per_block[i].get(name) or {} for i in range(len(per_block))]
    common = set.intersection(*(set(c) for c in cells)) if cells else set()
    if not common:
        return {"verdict": "INCONCLUSIVE", "why": "no measurements"}
    missing = sorted(c for c in common if any(v is None for block in cells for v in block[c]))
    if missing:
        return {"verdict": "INCONCLUSIVE", "why": f"missing values in {len(missing)} cell(s), e.g. {missing[0]}"}
    cells = [{c: block[c] for c in common} for block in cells]

    scores = [block_score(spec, block) for block in cells]
    if any(score is None for score in scores):
        return {"verdict": "INCONCLUSIVE", "why": "a block has a zero or missing score"}
    per_pair = [math.log(scores[ib] / scores[ia]) for ia, ib in pair_index]
    n = len(per_pair)
    point = sum(per_pair) / n
    sigma = endpoint["noise_pct"] / 100
    spread = statistics.variance(per_pair) if n > 1 else 0.0
    session = spread > 2 * sigma ** 2
    se = math.sqrt(max(2 * sigma ** 2, spread) / n)
    t = t_quantile(spec["alpha"], n - 1 if session else spec["noise_df"])
    lo, hi = point - t * se, point + t * se
    pct = lambda x: round(100 * (math.exp(x) - 1), 2)
    result = {"effect_pct": pct(point), "lower_pct": pct(lo), "upper_pct": pct(hi), "margin_pct": endpoint["margin_pct"],
              "se_pct": round(100 * se, 2), "t": t, "noise_source": "session" if session else "registered",
              "per_pair_pct": [pct(d) for d in per_pair], "cells": len(common)}
    if math.log(1 - margin) < lo:
        result["verdict"] = "PASS"
    elif hi < math.log(1 - margin):
        result["verdict"] = "REGRESSION"
    else:
        result["verdict"] = "INCONCLUSIVE"
        result["why"] = "the interval crosses the margin: too little precision to call it (add blocks)"
    return result


def strata(spec, per_block, pair_index):
    """Per-task decode and acceptance effects (reported, never pooled into the verdict)."""
    out = {}
    for task in spec["strata"]:
        for name in ("decode", "acceptance"):
            sub = [{name: {c: v for c, v in (block.get(name) or {}).items() if f"|{task}|" in c}} for block in per_block]
            if all(s[name] for s in sub):
                out[f"{name}:{task}"] = endpoint_verdict(spec, name, sub, pair_index)
    return out


def verdict(spec: dict, blocks: list[tuple[str, str]], inject: dict | None = None) -> dict:
    check_spec(spec)
    per_block, failed, contexts = [], [], []
    for arm, path in blocks:
        values, context, bad = cell_values(Path(path))
        if arm == "B" and inject:
            for name, change in inject.items():
                for cell in values.get(name, {}):
                    values[name][cell] = [None if v is None else v * (1 + change) for v in values[name][cell]]
        per_block.append(values)
        failed.extend(f"{arm} {Path(path).name}: {b}" for b in bad)
        contexts.append({"arm": arm, "file": Path(path).name, "context": context})
    counts = {arm: sum(1 for a, _ in blocks if a == arm) for arm in ("A", "B")}
    pair_index = pairs_of(blocks)
    endpoints = {}
    for name, endpoint in spec["endpoints"].items():
        if min(counts.values()) < spec["min_blocks_per_arm"]:
            endpoints[name] = {"verdict": "INCONCLUSIVE", "why": f"blocks per arm {counts}, the spec needs "
                                                                f"{spec['min_blocks_per_arm']}"}
        elif failed:
            endpoints[name] = {"verdict": "INCONCLUSIVE", "why": f"{len(failed)} failed cell(s): {failed[0]}"}
        else:
            endpoints[name] = endpoint_verdict(spec, name, per_block, pair_index)
        endpoints[name]["gated"] = endpoint["gated"]
    for stratum in spec.get("stratum_gates", []):
        endpoints[f"decode:{stratum}"] = strata(spec, per_block, pair_index).get(f"decode:{stratum}",
                                                                                  {"verdict": "INCONCLUSIVE",
                                                                                   "why": "stratum missing"})
        endpoints[f"decode:{stratum}"]["gated"] = True
    gated = [e["verdict"] for e in endpoints.values() if e["gated"]]
    overall = ("REVERT" if "REGRESSION" in gated else "ADOPT-OK" if all(v == "PASS" for v in gated) else "INCONCLUSIVE")
    return {"spec_sha256": spec_digest(spec), "blocks": [f"{a}={Path(p).name}" for a, p in blocks], "overall": overall,
            "endpoints": endpoints, "strata": strata(spec, per_block, pair_index), "failed_cells": failed,
            "injected": inject or {}, "context": contexts}


def markdown(result: dict) -> str:
    lines = [f"# Speed gate: {result['overall']}", "", f"Spec sha256 `{result['spec_sha256']}`; blocks "
             + ", ".join(result["blocks"]) + (f"; injected {result['injected']}" if result["injected"] else ""), "",
             "| Endpoint | Gated | Verdict | Effect | One-sided bounds | Margin | Per pair |", "|---|---|---|---|---|---|---|"]
    for name, e in list(result["endpoints"].items()) + list(result["strata"].items()):
        lines.append(f"| {name} | {'yes' if e.get('gated') else 'no'} | {e['verdict']} | {e.get('effect_pct', '')}% | "
                     f"[{e.get('lower_pct', '')}%, {e.get('upper_pct', '')}%] | -{e.get('margin_pct', '')}% | "
                     f"{e.get('per_pair_pct', '')} |" if "effect_pct" in e else
                     f"| {name} | {'yes' if e.get('gated') else 'no'} | {e['verdict']} | | | | {e.get('why', '')} |")
    if result["failed_cells"]:
        lines += ["", "Failed cells:", *[f"- {f}" for f in result["failed_cells"]]]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spec", help="write the default spec (edit before hashing if the window needs it)")
    s.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("verdict")
    v.add_argument("--spec", type=Path, required=True)
    v.add_argument("--expect-sha256", help="refuse a spec whose digest differs from the one registered")
    v.add_argument("--json", type=Path)
    v.add_argument("--inject", default="", help="testing only: endpoint=fraction applied to B, e.g. decode=-0.03")
    v.add_argument("blocks", nargs="+", help="ARM<n>=bench.jsonl in run order, e.g. A1=... B1=... B2=... A2=...")
    args = parser.parse_args(argv)
    if args.cmd == "spec":
        check_spec(DEFAULT_SPEC)
        with args.out.open("x") as handle:
            handle.write(json.dumps(DEFAULT_SPEC, indent=1, sort_keys=True) + "\n")
        print(spec_digest(DEFAULT_SPEC))
        return 0
    spec = json.loads(args.spec.read_text())
    if args.expect_sha256 and spec_digest(spec) != args.expect_sha256:
        parser.error(f"spec digest {spec_digest(spec)} is not the registered {args.expect_sha256}")
    blocks = []
    for item in args.blocks:
        label, _, path = item.partition("=")
        if not path or label[:1] not in ("A", "B"):
            parser.error(f"block {item!r}: use A1=FILE or B1=FILE")
        blocks.append((label[0], path))
    inject = {k: float(x) for k, _, x in (p.partition("=") for p in args.inject.split(",") if p)}
    result = verdict(spec, blocks, inject)
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n")
    sys.stdout.write(markdown(result))
    return {"ADOPT-OK": 0, "INCONCLUSIVE": 2, "REVERT": 3}[result["overall"]]


if __name__ == "__main__":
    sys.exit(main())
