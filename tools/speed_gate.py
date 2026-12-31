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
- A cell is one row of the matrix (prefill length x concurrency; decode task x sampler x concurrency). Each
  endpoint has one block score, chosen so that sampled-text noise averages out (window 1 of 12-30: the same
  server never repeats an output, and acceptance follows the text):
    prefill     the weighted geometric mean over cells of the mean prefill tok/s (concurrency 1 weighs most);
    decode      the geometric mean of every decode request's tok/s (each sequence counts once);
    decode_c1   the same over the concurrency-1 requests only (the bench runs extra batch-1 reps): live traffic
                is 95% batch 1, and the all-sequence score gives batch 1 too little weight to protect it;
    acceptance  pooled over every decode cell: 1 + sum(accepted) / sum(drafts), each draft-bearing request round
                weighted once (AIPerf's token-weighted acceptance), never a mean of per-cell ratios;
    step_c1     reported, not gated: concurrency-1 verification rounds per client-visible decode second,
                sum(rounds) / sum(decode time). It separates a step-speed change from an acceptance change; it
                is not a pure compute measure (adaptive draft depth follows the text).
    aggregate   for a spec that names it (a concurrency-cap window): the geometric mean over the endpoint's
                decode cells of each cell's completion tokens / wall time, queueing included.
  Decode endpoints with no concurrency list score the manifest's matrix only, never the bench's wide
  (decode-only, above the matrix) batches.
  The effect is the mean over n pairs of d = log(B score / A score), reported as a percentage.
- Noise is registered in the spec: noise_pct is the standard deviation of one block's score between restarts
  of the same recipe (sigma), with its degrees of freedom, measured on earlier receipts and replaced by each A/A
  calibration. The pair variance is pooled from the registered value (2 sigma^2, noise_df) and this session's
  spread of the pair differences (s^2, n - 1), and the half-width of the one-sided bounds is
  t(noise_df + n - 1) * sqrt(pooled / n) at 1 - alpha. This is exact only if the registered noise and the
  session's share one variance; if the session is noisier, a true loss at the margin passes more often than
  alpha (two pairs, 7 df: about 8% at the registered noise, 16% at 1.5 times, 21% at twice it). So the noise is
  recalibrated on the frozen workload before each window, and a session whose pairs disagree by more than
  session_noise_max_ratio times the registered pair spread is INCONCLUSIVE: a fixed threshold, which an
  unchanged arm crosses about 1% of the time at 7 df and 4% at 3 df (two pairs).
- Verdict per endpoint, against its maximum tolerated regression m (never tighter than 0.5%):
    PASS          lower bound > -m      (non-inferior)
    REGRESSION    upper bound < -m      (a robust regression)
    INCONCLUSIVE  anything else, a missing metric, a failed cell, or fewer blocks than the spec asks for.
  An endpoint with min_gain_pct g (a treatment that must buy something) passes only on lower bound > +g.
  Overall: ADOPT-OK only when every gated endpoint passes; REVERT on any regression; else INCONCLUSIVE,
  which blocks adoption.
- A cell with any foreign request (flare_http_requests_total moved by more than the bench sent), or whose
  count could not be read, fails, and so does the verdict. Strata (per task, per concurrency) are reported as
  effects only, with no bounds or verdict: their noise is not calibrated. Context is reported, never gated.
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

SCHEMA = 3  # 3: decode_c1 gated, step_c1 reported only; a schema-2 spec gates no batch-1 decode
DEFAULT_SPEC = {
    "schema": SCHEMA,
    # The arm order, one restart (window) per block, fixed before the first restart: an INCONCLUSIVE result is
    # not extended with more blocks (that would be optional stopping); the candidate is not adopted.
    "design": "ABBA",
    "min_blocks_per_arm": 2,
    "alpha": 0.10,
    "session_noise_max_ratio": 3.5,
    # sigma of one block's score between restarts, same recipe. decode, acceptance and step_c1: pooled over the
    # five full receipts of 12-26/27 (200 tokens) and the four blocks of window 1 on 12-30 (512 tokens, identical
    # serving argv), 7 degrees of freedom, rounded up. decode_c1: a projection, 3.23% at 6-9 batch-1 sequences per
    # block (7 df) scaled to the bench's 48 (6 tasks x 8 reps). prefill: window 1 measured 0.48% (3 df); the
    # older 1.1% is kept as the larger. Window 1b's six-task A/A calibration (4 blocks, 3 df) came out at or under
    # every value here, and its pre-registered rule kept the larger value with its own df, so these stand.
    "endpoints": {
        "prefill": {"score": "cells", "margin_pct": 2.0, "noise_pct": 1.1, "noise_df": 3, "gated": True},
        "decode": {"score": "sequences", "margin_pct": 3.0, "noise_pct": 0.6, "noise_df": 7, "gated": True},
        "acceptance": {"score": "pooled", "margin_pct": 3.0, "noise_pct": 1.3, "noise_df": 7, "gated": True},
        "decode_c1": {"score": "sequences", "concurrency": [1], "margin_pct": 3.0, "noise_pct": 1.4, "noise_df": 7,
                      "gated": True},
        "step_c1": {"score": "round_rate", "concurrency": [1], "margin_pct": 3.0, "noise_pct": 1.2, "noise_df": 7,
                    "gated": False},
    },
    # Prefill cells only. Real traffic (TODO "Live counters, 12-29"): 95% of speculative programs run at batch 1,
    # so concurrency is weighted toward 1; every length counts the same. decode_c1 carries batch 1 for decode.
    "weights": {"concurrency": {"1": 0.55, "2": 0.2, "4": 0.15, "8": 0.1}},
    "strata": {"decode": ["task", "concurrency"], "acceptance": ["task", "concurrency"]},
    "rationale": {
        "decode": "3%: the largest per-request decode loss an agent user would not notice in a session; an observed "
                  "effect at the margin cannot pass, and a true loss at the margin passes with probability nominally "
                  "controlled at alpha under the common-variance model (more often when the session is noisier)",
        "prefill": "2%: cold prefill is rare in agent traffic (97.8% prefix reuse) but sets time to first token for "
                   "a new session; 2% of a 128K prefill is under half a second",
        "acceptance": "3%: at batch 1 decode speed moves about in proportion to acceptance length, so the decode "
                      "bound applies",
        "decode_c1": "3%: the decode bound, at the batch size most live traffic runs",
        "step_c1": "reported only: explains a decode_c1 change as step speed or acceptance",
        "scores": "window 1 (12-30): per-cell scores weighted to concurrency 1 rest on 9 sequences and moved 2-3% "
                  "between identical servers; every-sequence and token-pooled scores moved 0.5-1.3%",
        "floor": "no margin is tighter than 0.5%, the boot-to-boot floor",
        "alpha": "one-sided 90% per endpoint; a measured loss at the margin cannot pass. Per-endpoint power for an "
                 "unchanged arm is in the README; the whole gate passes less often than any one endpoint",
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
    if type(spec.get("schema")) is not int or spec["schema"] != SCHEMA:
        raise ValueError(f"spec schema {spec.get('schema')!r} is not {SCHEMA}: write a new spec with 'speed_gate.py spec'")
    for name, endpoint in spec["endpoints"].items():
        if not positive(endpoint.get("margin_pct")) or not 0.5 <= endpoint["margin_pct"] < 100:
            raise ValueError(f"{name}: a margin under 0.5% is tighter than the boot-to-boot floor (and under 100%)")
        if not positive(endpoint.get("noise_pct")) or type(endpoint.get("noise_df")) is not int \
                or endpoint["noise_df"] < 1:
            raise ValueError(f"{name}: the spec must register the block-to-block noise (noise_pct, noise_df >= 1)")
        if endpoint.get("score") not in SCORES:
            raise ValueError(f"{name}: score must be one of {sorted(SCORES)}")
        if "min_gain_pct" in endpoint and not positive(endpoint["min_gain_pct"]):
            raise ValueError(f"{name}: min_gain_pct must be a positive percentage")
        only = endpoint.get("concurrency")
        if only is not None and (not isinstance(only, list) or not only or any(type(c) is not int for c in only)):
            raise ValueError(f"{name}: concurrency must be a non-empty list of integers")
    if spec["min_blocks_per_arm"] < 2:
        raise ValueError("an ABBA gate needs at least two blocks per arm")
    if spec["alpha"] not in T_QUANTILE:
        raise ValueError("alpha must be 0.10 or 0.05")
    if not positive(spec.get("session_noise_max_ratio")) or spec["session_noise_max_ratio"] <= 1:
        raise ValueError("session_noise_max_ratio must be a finite number above 1")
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
WORKLOAD = ("schema", "engine", "seed", "model", "tokenizer_sha256", "temperature", "top_p", "reps", "c1_reps",
            "decode_budget",
            "warmup", "tasks", "max_model_len", "lengths", "concurrency", "wide_concurrency")
KINDS = ("prefill", "decode")


def positive(value) -> bool:
    """A finite number above zero; never a boolean (True == 1 in Python)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def request_mean(requests, key, concurrency):
    """The mean over a cell's requests, or None unless there are exactly `concurrency` positive finite values."""
    values = [r.get(key) for r in requests]
    if len(values) != concurrency or not all(positive(v) for v in values):
        return None
    return sum(values) / len(values)


def count(value) -> bool:
    """A finite number at or above zero; never a boolean."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def counters(record: dict) -> dict | None:
    """The cell's speculative counter deltas, or None unless they are whole counts that agree with each other and
    with the acceptance length the bench derived from them (the bench applies the same rules)."""
    delta = record.get("speculative_delta")
    if not isinstance(delta, dict):
        return None
    values = {k: delta.get(k) for k in ("accepted", "draft_tokens", "drafts", "rounds")}
    if not all(count(v) and float(v).is_integer() for v in values.values()):
        return None
    if not (values["drafts"] > 0 and values["accepted"] <= values["draft_tokens"]
            and values["drafts"] <= values["draft_tokens"] and values["drafts"] <= values["rounds"]):
        return None
    derived = record.get("acceptance_length")
    if not positive(derived) or not math.isclose(derived, 1 + values["accepted"] / values["drafts"], rel_tol=1e-9):
        return None
    return values


def decode_sample(record: dict, requests: list, concurrency: int) -> dict:
    """What every decode score needs from one cell: the request rates, the counter deltas, the decode time."""
    whole = type(concurrency) is int and concurrency > 0 and len(requests) == concurrency
    rates = [r.get("decode_tok_s") for r in requests]
    spans = [r.get("decode_span_s") for r in requests]
    delta = (counters(record) if whole else None) or {}
    tokens, wall = [r.get("completion_tokens") for r in requests], record.get("wall_s")
    aggregate = record.get("aggregate_tok_s")  # trusted only when it is what the tokens and the wall clock say
    honest = (whole and positive(aggregate) and positive(wall) and all(count(t) and t > 0 and float(t).is_integer() for t in tokens)
              and math.isclose(aggregate, sum(tokens) / wall, rel_tol=1e-9))
    return {"rates": rates if whole and all(positive(v) for v in rates) else None,
            "aggregate": aggregate if honest else None,
            "span": sum(spans) if whole and all(positive(v) for v in spans) else None,
            **{k: delta.get(k) for k in ("accepted", "drafts", "rounds")}}


def read_block(path: Path) -> dict:
    """One bench file -> its samples per kind, cell and rep, plus everything the verdict checks first."""
    block = {"rows": {kind: defaultdict(dict) for kind in KINDS}, "context": defaultdict(list), "failed": [],
             "inputs": {}, "manifest": {}, "digest": hashlib.sha256(path.read_bytes()).hexdigest()}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if "manifest" in record:
            block["manifest"] = record["manifest"]
            continue
        kind = record.get("kind")
        if kind not in KINDS:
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
        if rep in block["rows"][kind][cell]:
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
        block["rows"][kind][cell][rep] = (request_mean(requests, "prefill_tok_s", conc) if kind == "prefill"
                                          else decode_sample(record, requests, conc))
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


def sequences(samples: list) -> float | None:
    if not samples or any(not s["rates"] for s in samples):
        return None
    return math.exp(statistics.fmean(math.log(v) for s in samples for v in s["rates"]))


def pooled(samples: list) -> float | None:
    if not samples or not all(count(s["accepted"]) and positive(s["drafts"]) for s in samples):
        return None
    return 1 + sum(s["accepted"] for s in samples) / sum(s["drafts"] for s in samples)


def round_rate(samples: list) -> float | None:
    if not samples or not all(positive(s["rounds"]) and positive(s["span"]) for s in samples):
        return None
    return sum(s["rounds"] for s in samples) / sum(s["span"] for s in samples)


def aggregate(samples: list) -> float | None:
    if not samples or not all(s["aggregate"] for s in samples):
        return None
    return math.exp(statistics.fmean(math.log(s["aggregate"]) for s in samples))


SCORES = {"cells": "prefill", "sequences": "decode", "pooled": "decode", "round_rate": "decode",
          "aggregate": "decode"}


def endpoint_cells(spec: dict, name: str, block: dict) -> dict:
    """The cells one endpoint scores: {cell: {rep: sample}}."""
    endpoint = spec["endpoints"][name]
    cells = block["rows"][SCORES[endpoint["score"]]]
    only = endpoint.get("concurrency") or block["manifest"].get("concurrency") or []
    return {c: r for c, r in cells.items() if int(c.rsplit("|C", 1)[-1]) in only}


def score(spec: dict, name: str, cells: dict) -> float | None:
    kind = spec["endpoints"][name]["score"]
    if kind == "cells":
        return block_score(spec, cells)
    samples = [sample for reps in cells.values() for sample in reps.values()]
    return ({"sequences": sequences, "pooled": pooled, "round_rate": round_rate, "aggregate": aggregate}[kind](samples)
            if samples else None)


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
            or any(type(c) is not int or c < 1 for c in m["concurrency"]) \
            or not isinstance(m.get("top_p"), dict) or not isinstance(m.get("reps"), int):
        return "the manifest does not state the full matrix (lengths, concurrency, tasks, samplers, reps)"
    expected = {("prefill", f"prefill|L{n}|C{c}", r) for n in m["lengths"] for c in m["concurrency"]
                for r in range(m["reps"])}
    c1_reps = m.get("c1_reps", m["reps"])  # receipts before 12-30 ran batch 1 like every concurrency
    if type(c1_reps) is not int or c1_reps < m["reps"]:
        return "the manifest's c1_reps is not a count of at least reps"
    expected |= {("decode", f"decode|{t}|{s}|C{c}", r) for t in m["tasks"] for s in m["top_p"]
                 for c in m["concurrency"] for r in range(c1_reps if c == 1 else m["reps"])}
    wide = m.get("wide_concurrency", [])  # absent in receipts that ran no wide batch
    if not isinstance(wide, list) or len(set(map(str, wide))) != len(wide) \
            or any(type(c) is not int or c <= max(m["concurrency"]) for c in wide):
        return "the manifest's wide_concurrency is not a list of distinct batch sizes above the matrix"
    expected |= {("decode", f"decode|{t}|{s}|C{c}", r) for t in m["tasks"] for s in m["top_p"] for c in wide
                 for r in range(m["reps"])}
    for b in read:
        keys = {(kind, cell, rep) for kind, cells in b["rows"].items() for cell, reps in cells.items()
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


def endpoint_verdict(spec, name, cells, pair_index, scale=None):
    """cells: per block, {cell: {rep: sample}} of this endpoint; scale: per block, a factor on its score (testing)."""
    endpoint = spec["endpoints"][name]
    margin = endpoint["margin_pct"] / 100
    scores = [score(spec, name, block) for block in cells]
    if not cells[0] or any(s is None for s in scores):
        return {"verdict": "INCONCLUSIVE", "why": "a block has a missing, partial or non-positive value"}
    scores = [s * (scale[i] if scale else 1) for i, s in enumerate(scores)]
    if not all(positive(s) for s in scores):
        return {"verdict": "INCONCLUSIVE", "why": "a scaled score is not positive"}
    per_pair = [math.log(scores[ib] / scores[ia]) for ia, ib in pair_index]
    n = len(per_pair)
    point = sum(per_pair) / n
    registered = 2 * (endpoint["noise_pct"] / 100) ** 2  # variance of one pair difference
    session = statistics.variance(per_pair) if n > 1 else 0.0
    df = endpoint["noise_df"] + n - 1
    half = t_quantile(spec["alpha"], df) * math.sqrt((endpoint["noise_df"] * registered + (n - 1) * session) / df / n)
    lo, hi = point - half, point + half
    pct = lambda x: round(100 * (math.exp(x) - 1), 2)
    ratio = math.sqrt(session / registered)
    result = {"effect_pct": pct(point), "lower_pct": pct(lo), "upper_pct": pct(hi), "margin_pct": endpoint["margin_pct"],
              "half_width_pct": round(100 * half, 2), "session_noise_ratio": round(ratio, 2),
              "per_pair_pct": [pct(d) for d in per_pair], "cells": len(cells[0])}
    if ratio > spec["session_noise_max_ratio"]:
        result["verdict"] = "INCONCLUSIVE"
        result["why"] = (f"the pairs disagree {ratio:.1f}x more than the registered noise allows "
                         f"(limit {spec['session_noise_max_ratio']}): recalibrate before judging")
    elif hi < math.log(1 - margin):
        result["verdict"] = "REGRESSION"
    elif "min_gain_pct" in endpoint:
        if math.log(1 + endpoint["min_gain_pct"] / 100) < lo:
            result["verdict"] = "PASS"
        else:
            result["verdict"] = "INCONCLUSIVE"
            result["why"] = f"the lower bound does not clear the required gain of +{endpoint['min_gain_pct']}%"
    elif math.log(1 - margin) < lo:
        result["verdict"] = "PASS"
    else:
        result["verdict"] = "INCONCLUSIVE"
        result["why"] = "the interval crosses the margin: too little precision to call it"
    return result


def effect_only(spec, name, cells, pair_index, scale):
    """A stratum's effect and per-pair changes, with no bounds or verdict: its noise is not calibrated."""
    scores = [score(spec, name, block) for block in cells]
    if any(s is None for s in scores):
        return {"verdict": "-", "why": "a block has a missing, partial or non-positive value"}
    scores = [s * scale[i] for i, s in enumerate(scores)]
    if not all(positive(s) for s in scores):
        return {"verdict": "-", "why": "a scaled score is not positive"}
    per_pair = [math.log(scores[ib] / scores[ia]) for ia, ib in pair_index]
    pct = lambda x: round(100 * (math.exp(x) - 1), 2)
    return {"verdict": "-", "effect_pct": pct(sum(per_pair) / len(per_pair)), "per_pair_pct": [pct(d) for d in per_pair]}


def strata_of(spec: dict, name: str, manifest: dict) -> dict:
    """Reported subsets of an endpoint's cells: {label: predicate on the cell key}."""
    out = {}
    for by in spec.get("strata", {}).get(name, []):
        if by == "task":
            out.update({f"{name}:{t}": (lambda c, t=t: f"|{t}|" in c) for t in manifest.get("tasks", [])})
        elif by == "concurrency":
            sizes = spec["endpoints"][name].get("concurrency") or manifest.get("concurrency", [])
            out.update({f"{name}:C{k}": (lambda c, k=k: c.endswith(f"|C{k}")) for k in sizes})
    return out


def verdict(spec: dict, blocks: list[tuple[str, str]], inject: dict | None = None) -> dict:
    check_spec(spec)
    read = [read_block(Path(path)) for _, path in blocks]
    failed = [f"{arm} {Path(path).name}: {f}" for (arm, path), b in zip(blocks, read, strict=True) for f in b["failed"]]
    problem = "; ".join(filter(None, [design_problem(spec, blocks, read),
                                      f"{len(failed)} failed cell(s): {failed[0]}" if failed else None]))
    pairs = [] if problem else pairs_of(blocks)
    endpoints, strata = {}, {}
    for name, endpoint in spec["endpoints"].items():
        # testing only: scale arm B's score of this endpoint
        scale = [1 + (inject or {}).get(name, 0) if arm == "B" else 1 for arm, _ in blocks]
        missing = []
        if not problem:  # the design is valid, so the manifest's sizes are lists of integers
            m = read[0]["manifest"]  # an endpoint's registered sizes must all have been measured
            sizes = m["concurrency"] + (m.get("wide_concurrency", []) if SCORES[endpoint["score"]] == "decode" else [])
            missing = [c for c in endpoint.get("concurrency") or [] if c not in sizes]
        if problem or missing:
            endpoints[name] = {"verdict": "INCONCLUSIVE",
                               "why": problem or f"the bench measured no batch of {missing[0]} for this endpoint"}
        else:
            cells = [endpoint_cells(spec, name, b) for b in read]
            endpoints[name] = endpoint_verdict(spec, name, cells, pairs, scale)
            for label, keep in strata_of(spec, name, read[0]["manifest"]).items():  # reported, never gated
                sub = [{c: r for c, r in block.items() if keep(c)} for block in cells]
                if sub[0]:
                    strata[label] = effect_only(spec, name, sub, pairs, scale)
        endpoints[name]["gated"] = endpoint["gated"]
        if "min_gain_pct" in endpoint:
            endpoints[name]["min_gain_pct"] = endpoint["min_gain_pct"]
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
    notes = []
    for name, e in list(result["endpoints"].items()) + list(result["strata"].items()):
        gated = "yes" if e.get("gated") else "no"
        if "effect_pct" not in e:
            gain = f"gain > +{e['min_gain_pct']}%" if "min_gain_pct" in e else ""
            lines.append(f"| {name} | {gated} | {e['verdict']} | | | {gain} | {e.get('why', '')} |")
            continue
        bounds = f"[{e['lower_pct']}%, {e['upper_pct']}%]" if "lower_pct" in e else "not calibrated"
        margin = f"-{e['margin_pct']}%" if "margin_pct" in e else ""
        margin += f", gain > +{e['min_gain_pct']}%" if "min_gain_pct" in e else ""
        lines.append(f"| {name} | {gated} | {e['verdict']} | {e['effect_pct']}% | {bounds} | {margin} | "
                     f"{e['per_pair_pct']} |")
        if e.get("why") and "lower_pct" in e:
            notes.append(f"- {name}: {e['why']} (session noise {e.get('session_noise_ratio')}x the registered)")
    if notes:
        lines += ["", "Notes:", *notes]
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
    if not all(k in spec["endpoints"] and -1 < v < 1 for k, v in inject.items()):
        parser.error("--inject takes endpoint=fraction with a spec endpoint and a fraction between -1 and 1")
    result = verdict(spec, blocks, inject)
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n")
    sys.stdout.write(markdown(result))
    return {"ADOPT-OK": 0, "INCONCLUSIVE": 2, "REVERT": 3}[result["overall"]]


if __name__ == "__main__":
    sys.exit(main())
