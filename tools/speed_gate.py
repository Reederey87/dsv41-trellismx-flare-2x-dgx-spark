"""Reproducible speed gate for A/B windows (TODO P1-2). Stdlib only; runs on the Mac over copied bench receipts.

  uv run tools/speed_gate.py spec --out WINDOW/gate-spec.json      # before the restart; prints the spec's sha256
  uv run tools/speed_gate.py verdict --spec WINDOW/gate-spec.json --expect-sha256 SHA \\
      A1=bench-a1.jsonl B1=bench-b1.jsonl B2=bench-b2.jsonl A2=bench-a2.jsonl [--json OUT] [--inject decode=-0.03]

Design (pre-registered in the spec, never tuned on the data it judges):
- Each bench file is one restart block of one arm (A = control, B = treatment), run in the registered order
  (A B B A), so a linear drift over the session cancels in the pairs (A1, B1) and (A2, B2). Before any number
  is looked at, the blocks must be exactly that order (no extension: a longer design is registered as such),
  distinct receipts from distinct windows and server starts, with the same workload
  manifest, the same cells and reps and the same prompts; every cell complete (no skipped row, exactly C
  positive values) and checked for foreign requests. Anything else is INCONCLUSIVE.
- A cell is one row of the matrix (prefill length x concurrency; decode task x sampler x concurrency). Its value
  in a block is the mean over that block's reps of the per-request mean (prefill tok/s, decode tok/s) or of the
  acceptance length 1 + accepted/drafts from that cell's own counter deltas.
- An endpoint's block score is the weighted geometric mean of its cells (weights frozen in the spec). The effect
  is the mean over n pairs of d = log(B score / A score), reported as a percentage.
- Noise is defined, not guessed from two pairs: noise_pct in the spec is the standard deviation of one block's
  score between restarts of the same recipe (sigma), measured on earlier receipts and replaced by each A/A
  calibration. A resampled interval over two pairs was far too narrow (an injected 3% loss passed), so the
  half-width of the one-sided bounds is the larger of t(noise_df) * sqrt(2 sigma^2 / n) (registered noise) and
  t(n - 1) * s / sqrt(n) (this session's spread s of the pair differences), Student quantiles at 1 - alpha, as
  arXiv 2610.23700 recommends for n <= 3 instead of a bootstrap. alpha is a nominal upper bound: with two
  pairs and the registered noise, a true loss at the margin passes about 3% of the time (simulated).
- Verdict per endpoint, against its maximum tolerated regression m (never tighter than 0.5%):
    PASS          lower bound > -m      (non-inferior)
    REGRESSION    upper bound < -m      (a robust regression)
    INCONCLUSIVE  anything else, a missing metric, a failed cell, or fewer blocks than the spec asks for.
  Overall: ADOPT-OK only when every gated endpoint passes; REVERT on any regression; else INCONCLUSIVE,
  which blocks adoption.
- A cell with any foreign request (flare_http_requests_total moved by more than the bench sent), or whose
  count could not be read, fails, and so does the verdict. Strata and context are reported, never gated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_SPEC = {
    "schema": 1,
    # The arm order, one restart (window) per block, fixed before the first restart: an INCONCLUSIVE result is
    # not extended with more blocks (that would be optional stopping); the candidate is not adopted.
    "design": "ABBA",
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
    "rationale": {
        "decode": "3%: the largest per-request decode loss an agent user would not notice in a session; an observed "
                  "effect at the margin cannot pass, and a true loss at the margin passes with probability below alpha",
        "prefill": "2%: cold prefill is rare in agent traffic (97.8% prefix reuse) but sets time to first token for "
                   "a new session; 2% of a 128K prefill is under half a second",
        "acceptance": "3%: at batch 1 decode speed moves about in proportion to acceptance length, so the decode "
                      "bound applies",
        "floor": "no margin is tighter than 0.5%, the boot-to-boot floor",
        "alpha": "one-sided 90%: with ABBA and the registered noise an unchanged arm passes and a measured loss "
                 "at the margin cannot; a tighter alpha leaves acceptance inconclusive without more blocks",
    },
}


# One-sided Student t quantiles at 0.90 and 0.95 for 1-30 degrees of freedom; beyond 30 the df-30 value, which
# is slightly wider than the true quantile (conservative).
T_QUANTILE = {0.10: (3.078, 1.886, 1.638, 1.533, 1.476, 1.440, 1.415, 1.397, 1.383, 1.372, 1.363, 1.356, 1.350,
                     1.345, 1.341, 1.337, 1.333, 1.330, 1.328, 1.325, 1.323, 1.321, 1.319, 1.318, 1.316, 1.315,
                     1.314, 1.313, 1.311, 1.310),
              0.05: (6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812, 1.796, 1.782, 1.771,
                     1.761, 1.753, 1.746, 1.740, 1.734, 1.729, 1.725, 1.721, 1.717, 1.714, 1.711, 1.708, 1.706,
                     1.703, 1.701, 1.699, 1.697)}


def t_quantile(alpha: float, df: int) -> float:
    return T_QUANTILE[alpha][min(df, len(T_QUANTILE[alpha])) - 1]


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
    if not any(endpoint["gated"] for endpoint in spec["endpoints"].values()):
        raise ValueError("the spec gates no endpoint")
    if not spec["design"] or set(spec["design"]) != {"A", "B"} or spec["design"].count("A") != spec["design"].count("B"):
        raise ValueError("the design is a balanced sequence of A and B blocks, e.g. ABBA")
    if spec["design"].count("A") < spec["min_blocks_per_arm"]:
        raise ValueError("the design has fewer blocks per arm than min_blocks_per_arm")


# --- reading receipts ---------------------------------------------------------------------------------

# Manifest fields that define the workload: every block of one verdict must carry the same values.
SHA256 = re.compile(r"[0-9a-f]{64}")
IDENTITY = {"window": re.compile(r"[A-Za-z0-9._-]+"), "server_start": re.compile(r"[0-9a-f-]{36}:[0-9]+")}
WORKLOAD = ("schema", "engine", "seed", "model", "tokenizer_sha256", "temperature", "top_p", "reps", "decode_budget",
            "warmup", "tasks", "max_model_len", "lengths", "concurrency")
METRIC = {"prefill": "prefill_tok_s", "decode": "decode_tok_s"}


def positive(value) -> bool:
    """A finite number above zero; never a boolean (True == 1 in Python)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def request_mean(requests, key, concurrency):
    """The mean over a cell's requests, or None unless there are exactly `concurrency` positive finite values."""
    values = [r.get(key) for r in requests]
    if len(values) != concurrency or not all(positive(v) for v in values):
        return None
    return sum(values) / len(values)


def read_block(path: Path) -> dict:
    """One bench file -> its values per endpoint, cell and rep, plus everything the verdict checks first."""
    block = {"values": defaultdict(lambda: defaultdict(dict)), "context": defaultdict(list), "failed": [],
             "inputs": {}, "manifest": {}, "digest": hashlib.sha256(path.read_bytes()).hexdigest()}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if "manifest" in record:
            block["manifest"] = record["manifest"]
            continue
        kind = record.get("kind")
        if kind not in METRIC:
            continue
        conc, rep = record["concurrency"], record.get("rep")
        if kind == "prefill":
            cell = f"prefill|L{record['length']}|C{conc}"
        else:  # receipts before the sampler field used top_p 0.95
            cell = f"decode|{record['task']}|{record.get('sampler', 'glm')}|C{conc}"
        where = f"{cell} rep {rep}"
        if record.get("skipped"):
            block["failed"].append(f"{where}: skipped ({record['skipped']})")
            continue
        if rep in block["values"][kind][cell]:
            block["failed"].append(f"{where}: recorded twice")
            continue
        foreign = record.get("foreign_requests")
        if type(foreign) is not int:  # None, absent, a boolean or text: the count was not taken
            block["failed"].append(f"{where}: contamination not checked")
        elif foreign != 0:
            block["failed"].append(f"{where}: {foreign} foreign request(s)")
        requests = record.get("requests") or []
        hashes = [r.get("input_sha256") for r in requests]
        if not all(isinstance(h, str) and SHA256.fullmatch(h) for h in hashes):
            block["failed"].append(f"{where}: a request has no prompt sha256")
        block["inputs"][(cell, rep)] = sorted(map(str, hashes))
        block["context"][cell].append(record.get("context"))
        block["values"][kind][cell][rep] = request_mean(requests, METRIC[kind], conc)
        if kind == "decode":
            block["values"]["acceptance"][cell][rep] = record.get("acceptance_length")
    return block


def weight(spec: dict, cell: str) -> float:
    conc = cell.rsplit("|C", 1)[-1]
    if conc not in spec["weights"]["concurrency"]:
        raise ValueError(f"{cell}: concurrency {conc} has no registered weight")
    return float(spec["weights"]["concurrency"][conc])


def block_score(spec: dict, cells: dict) -> float | None:
    """Weighted geometric mean over cells of the mean over reps; None if any value is missing or not positive."""
    total = acc = 0.0
    for cell, reps in sorted(cells.items()):
        values = list(reps.values())
        if not values or not all(positive(v) for v in values):
            return None
        w = weight(spec, cell)
        total += w
        acc += w * math.log(sum(values) / len(values))
    return math.exp(acc / total) if total else None


# --- the verdict --------------------------------------------------------------------------------------

def design_problem(spec: dict, blocks: list[tuple[str, str]], read: list[dict]) -> str | None:
    """Why these blocks are not one registered experiment, or None."""
    arms = "".join(arm for arm, _ in blocks)
    if arms != spec["design"]:
        return f"arm order {arms} is not the registered {spec['design']}"
    if len({b["digest"] for b in read}) != len(read):
        return "the same receipt is given twice"
    for key, form in IDENTITY.items():  # a window label, and boot id:start ticks of rank 0's serving process
        seen = [b["manifest"].get(key) for b in read]
        if not all(isinstance(v, str) and form.fullmatch(v) for v in seen) or len(set(seen)) != len(seen):
            return f"each block must come from its own restart: manifest {key} missing, malformed or repeated"
    for key in WORKLOAD:
        if len({json.dumps(b["manifest"].get(key), sort_keys=True) for b in read}) != 1:
            return f"the workload differs between blocks ({key})"
    m = read[0]["manifest"]
    if not all(isinstance(m.get(k), list) and m[k] for k in ("lengths", "concurrency", "tasks")) \
            or not isinstance(m.get("top_p"), dict) or not isinstance(m.get("reps"), int):
        return "the manifest does not state the full matrix (lengths, concurrency, tasks, samplers, reps)"
    expected = {("prefill", f"prefill|L{n}|C{c}", r) for n in m["lengths"] for c in m["concurrency"]
                for r in range(m["reps"])}
    expected |= {(kind, f"decode|{t}|{s}|C{c}", r) for kind in ("decode", "acceptance") for t in m["tasks"]
                 for s in m["top_p"] for c in m["concurrency"] for r in range(m["reps"])}
    for b in read:
        keys = {(kind, cell, rep) for kind, cells in b["values"].items() for cell, reps in cells.items()
                for rep in reps}
        if keys != expected:
            gap = sorted(expected - keys)[:1] or sorted(keys - expected)[:1]
            return f"a block does not hold the full registered matrix (first difference: {gap})"
    if any(b["inputs"] != read[0]["inputs"] for b in read):
        return "the prompts differ between blocks"
    return None


def pairs_of(blocks: list[tuple[str, str]]) -> list[tuple[int, int]]:
    """Order-preserving pairs of the i-th A with the i-th B (ABBA -> (A1,B1), (A2,B2))."""
    a = [i for i, (arm, _) in enumerate(blocks) if arm == "A"]
    b = [i for i, (arm, _) in enumerate(blocks) if arm == "B"]
    return list(zip(a, b, strict=True))


def endpoint_verdict(spec, name, cells, pair_index):
    """cells: per block, {cell: {rep: value}} of this endpoint."""
    endpoint = spec["endpoints"][name]
    margin = endpoint["margin_pct"] / 100
    scores = [block_score(spec, block) for block in cells]
    if not cells[0] or any(score is None for score in scores):
        return {"verdict": "INCONCLUSIVE", "why": "a block has a missing, partial or non-positive value"}
    per_pair = [math.log(scores[ib] / scores[ia]) for ia, ib in pair_index]
    n = len(per_pair)
    point = sum(per_pair) / n
    sigma = endpoint["noise_pct"] / 100
    # The wider of the registered noise (its own degrees of freedom) and this session's spread (n - 1).
    registered = t_quantile(spec["alpha"], spec["noise_df"]) * math.sqrt(2 * sigma ** 2 / n)
    session = t_quantile(spec["alpha"], n - 1) * math.sqrt(statistics.variance(per_pair) / n) if n > 1 else 0.0
    half = max(registered, session)
    lo, hi = point - half, point + half
    pct = lambda x: round(100 * (math.exp(x) - 1), 2)
    result = {"effect_pct": pct(point), "lower_pct": pct(lo), "upper_pct": pct(hi), "margin_pct": endpoint["margin_pct"],
              "half_width_pct": round(100 * half, 2), "noise_source": "session" if session > registered else "registered",
              "per_pair_pct": [pct(d) for d in per_pair], "cells": len(cells[0])}
    if math.log(1 - margin) < lo:
        result["verdict"] = "PASS"
    elif hi < math.log(1 - margin):
        result["verdict"] = "REGRESSION"
    else:
        result["verdict"] = "INCONCLUSIVE"
        result["why"] = "the interval crosses the margin: too little precision to call it"
    return result


def verdict(spec: dict, blocks: list[tuple[str, str]], inject: dict | None = None) -> dict:
    check_spec(spec)
    read = [read_block(Path(path)) for _, path in blocks]
    if inject:  # testing only: scale arm B's values
        for (arm, _), block in zip(blocks, read, strict=True):
            for name, change in inject.items():
                for reps in block["values"][name].values() if arm == "B" else ():
                    for rep, v in reps.items():
                        reps[rep] = None if v is None else v * (1 + change)
    failed = [f"{arm} {Path(path).name}: {f}" for (arm, path), b in zip(blocks, read, strict=True) for f in b["failed"]]
    problem = "; ".join(filter(None, [design_problem(spec, blocks, read),
                                      f"{len(failed)} failed cell(s): {failed[0]}" if failed else None]))
    endpoints, strata = {}, {}
    for name, endpoint in spec["endpoints"].items():
        if problem:
            endpoints[name] = {"verdict": "INCONCLUSIVE", "why": problem}
        else:
            endpoints[name] = endpoint_verdict(spec, name, [b["values"][name] for b in read], pairs_of(blocks))
            for task in spec["strata"]:  # reported only, never part of the verdict
                sub = [{c: r for c, r in b["values"][name].items() if f"|{task}|" in c} for b in read]
                if name in ("decode", "acceptance") and sub[0]:
                    strata[f"{name}:{task}"] = endpoint_verdict(spec, name, sub, pairs_of(blocks))
        endpoints[name]["gated"] = endpoint["gated"]
    gated = [e["verdict"] for e in endpoints.values() if e["gated"]]
    overall = ("REVERT" if "REGRESSION" in gated else "ADOPT-OK" if all(v == "PASS" for v in gated) else "INCONCLUSIVE")
    return {"spec_sha256": spec_digest(spec), "blocks": [f"{a}={Path(p).name}" for a, p in blocks], "overall": overall,
            "endpoints": endpoints, "strata": strata, "failed_cells": failed, "injected": inject or {},
            "context": [{"arm": arm, "file": Path(path).name, "context": dict(b["context"])}
                        for (arm, path), b in zip(blocks, read, strict=True)]}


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
    v.add_argument("--expect-sha256", required=True, help="the digest registered before the first restart")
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
    if spec_digest(spec) != args.expect_sha256:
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
