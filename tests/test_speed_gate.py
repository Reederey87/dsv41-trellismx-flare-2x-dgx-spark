"""The speed gate (TODO P1-2) and the tool-calling smoke slice (M-4): bench receipts from a fake Flare server go
through tools/speed_gate.py end to end; synthetic ABBA receipts check the verdict rules."""

from __future__ import annotations

import hashlib
import http.server
import importlib.util
import json
import math
import random
import statistics
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WINDOW = ROOT / "windows" / "lil-gb10"


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


gate = load(ROOT / "tools" / "speed_gate.py")


# --- synthetic ABBA receipts ------------------------------------------------------------------------------

LENGTHS, CONCURRENCY, TASKS = (8192, 32768), (1, 2, 4, 8), ("prose", "code", "structured")


def manifest(window, reps=3, **change):
    return dict({"schema": 1, "engine": "flare", "seed": 20261230, "model": "m", "tokenizer_sha256": "t",
                 "temperature": 1.0, "top_p": {"deepseek": 1.0}, "reps": reps, "c1_reps": reps + 2, "decode_budget": 512,
                 "warmup": "full", "tasks": list(TASKS), "max_model_len": 1048576, "lengths": list(LENGTHS),
                 "concurrency": list(CONCURRENCY), "window": window, "server_start": f"{uuid.uuid5(uuid.NAMESPACE_URL, window)}:{len(window)}"}, **change)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


ENDPOINTS = ("prefill", "decode", "decode_c1", "acceptance", "step_c1")


def decode_row(task, rep, conc, rate, accept, step):
    """A decode cell whose counters are whole and agree with each other, as the bench writes them."""
    drafts = 1000 * conc  # request-rounds that carried a draft; every round did
    accepted = round((accept - 1) * drafts)
    return {"kind": "decode", "task": task, "sampler": "deepseek", "rep": rep, "concurrency": conc,
            "foreign_requests": 0, "acceptance_length": 1 + accepted / drafts,
            "speculative_delta": {"accepted": float(accepted), "drafts": float(drafts), "rounds": float(drafts),
                                  "draft_tokens": float(7 * drafts)},
            "requests": [{"decode_tok_s": rate, "decode_span_s": 1000 / step,
                          "input_sha256": sha(f"d{task}-{rep}-{i}")} for i in range(conc)]}


def receipt(path: Path, scale: dict, rng: random.Random, block_noise=0.003, rep_noise=0.005, foreign=0, reps=3,
            wide=(), **manifest_change):
    """One bench file: every prefill and decode cell, with block-level and rep-level noise. scale["decode_c1"]
    changes only the batch-1 decode rates."""
    block = {k: 1 + rng.gauss(0, block_noise) for k in (*ENDPOINTS, "aggregate")}
    head = manifest(f"lil-{path.stem}", reps, **(({"wide_concurrency": list(wide)} if wide else {}) | manifest_change))
    rows = [{"manifest": head}]
    for rep in range(head["c1_reps"]):
        for conc in CONCURRENCY:
            if rep >= reps and conc != 1:
                continue
            for length in LENGTHS if rep < reps else ():
                value = 2000 * scale.get("prefill", 1) * block["prefill"] * (1 + rng.gauss(0, rep_noise))
                rows.append({"kind": "prefill", "rep": rep, "concurrency": conc, "length": length,
                             "foreign_requests": foreign,
                             "requests": [{"prefill_tok_s": value, "input_sha256": sha(f"p{length}-{rep}-{i}")}
                                          for i in range(conc)]})
            for task in TASKS:
                c1 = scale.get("decode_c1", 1) * block["decode_c1"] if conc == 1 else 1
                rate = 40 / conc ** 0.3 * scale.get("decode", 1) * block["decode"] * c1 * (1 + rng.gauss(0, rep_noise))
                accept = 2.5 * scale.get("acceptance", 1) * block["acceptance"] * (1 + rng.gauss(0, rep_noise))
                step = 20 * scale.get("step_c1", 1) * block["step_c1"] * (1 + rng.gauss(0, rep_noise))
                rows.append(decode_row(task, rep, conc, rate, accept, step))
        for conc in wide if rep < reps else ():  # decode-only batches above the matrix
            for task in TASKS:
                row = decode_row(task, rep, conc, 20, 2.5, 20)
                for r in row["requests"]:
                    r["completion_tokens"] = 512
                rate = 150 * scale.get("aggregate", 1) * block["aggregate"] * (1 + rng.gauss(0, rep_noise))
                row["wall_s"] = 512 * conc / rate
                row["aggregate_tok_s"] = 512 * conc / row["wall_s"]  # as the bench derives it
                rows.append(row)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def abba(tmp_path, scale_b=None, seed=1, **kw):
    rng = random.Random(seed)
    scale_b = scale_b or {}
    return [("A", receipt(tmp_path / "a1.jsonl", {}, rng, **kw)), ("B", receipt(tmp_path / "b1.jsonl", scale_b, rng, **kw)),
            ("B", receipt(tmp_path / "b2.jsonl", scale_b, rng, **kw)), ("A", receipt(tmp_path / "a2.jsonl", {}, rng, **kw))]


def edit(path, change):
    """Rewrite a receipt's rows through change(rows) -> rows."""
    rows = [json.loads(x) for x in Path(path).read_text().splitlines()]
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in change(rows)))


def why(result):
    assert result["overall"] == "INCONCLUSIVE", result["overall"]
    return result["endpoints"]["decode"]["why"]


@pytest.mark.parametrize("seed", range(5))
def test_an_unchanged_arm_passes_in_a_session_much_quieter_than_registered(tmp_path, seed):
    result = gate.verdict(gate.DEFAULT_SPEC, abba(tmp_path, seed=seed, block_noise=0.001))
    assert result["overall"] == "ADOPT-OK", result["endpoints"]
    assert set(result["endpoints"]) == set(ENDPOINTS) and not result["endpoints"]["step_c1"]["gated"]


@pytest.mark.parametrize(("inject", "endpoint"), [({"decode": -0.03}, "decode"), ({"prefill": -0.02}, "prefill"),
                                                  ({"acceptance": -0.03}, "acceptance"),
                                                  ({"decode_c1": -0.03}, "decode_c1")])
@pytest.mark.parametrize("seed", range(5))
def test_an_injected_margin_loss_in_these_seeded_sessions_does_not_pass(tmp_path, inject, endpoint, seed):
    result = gate.verdict(gate.DEFAULT_SPEC, abba(tmp_path, seed=seed), inject)
    assert result["endpoints"][endpoint]["verdict"] != "PASS"
    assert result["overall"] != "ADOPT-OK"


def test_a_batch_one_slowdown_the_all_sequence_score_misses_reverts(tmp_path):
    result = gate.verdict(gate.DEFAULT_SPEC, abba(tmp_path, {"decode_c1": 0.89}))
    assert result["endpoints"]["decode"]["verdict"] == "PASS"  # batch 1 is a small share of all sequences
    assert result["endpoints"]["decode_c1"]["verdict"] == "REGRESSION" and result["overall"] == "REVERT"


def test_a_large_regression_reverts(tmp_path):
    result = gate.verdict(gate.DEFAULT_SPEC, abba(tmp_path, {"decode": 0.9}))
    assert result["endpoints"]["decode"]["verdict"] == "REGRESSION" and result["overall"] == "REVERT"
    assert result["endpoints"]["decode"]["effect_pct"] == pytest.approx(-10, abs=1)


def ab_ba(tmp_path, b1, b2, endpoint="decode"):
    rng = random.Random(3)
    return [("A", receipt(tmp_path / "a1.jsonl", {}, rng, block_noise=0, rep_noise=0)),
            ("B", receipt(tmp_path / "b1.jsonl", {endpoint: b1}, rng, block_noise=0, rep_noise=0)),
            ("B", receipt(tmp_path / "b2.jsonl", {endpoint: b2}, rng, block_noise=0, rep_noise=0)),
            ("A", receipt(tmp_path / "a2.jsonl", {}, rng, block_noise=0, rep_noise=0))]


def test_pairs_that_disagree_widen_the_interval_past_the_registered_noise(tmp_path):
    (tmp_path / "q").mkdir()
    quiet = gate.verdict(gate.DEFAULT_SPEC, ab_ba(tmp_path / "q", 0.995, 0.995))["endpoints"]["decode"]
    loud = gate.verdict(gate.DEFAULT_SPEC, ab_ba(tmp_path, 0.985, 1.005))["endpoints"]["decode"]
    assert quiet["effect_pct"] == pytest.approx(loud["effect_pct"], abs=0.02)
    assert loud["half_width_pct"] > quiet["half_width_pct"] and 1 < loud["session_noise_ratio"] < 3.5


def test_a_session_far_noisier_than_registered_is_inconclusive_even_inside_the_margin(tmp_path):
    result = gate.verdict(gate.DEFAULT_SPEC, ab_ba(tmp_path, 0.98, 1.03))
    decode = result["endpoints"]["decode"]
    assert decode["verdict"] == "INCONCLUSIVE" and "recalibrate" in decode["why"]
    assert decode["lower_pct"] > -decode["margin_pct"] and decode["session_noise_ratio"] > 3.5
    assert "recalibrate" in gate.markdown(result)  # the reason is in the report, not only the JSON


def test_the_pooled_interval_with_session_spread_is_the_registered_arithmetic():
    spec = gate.DEFAULT_SPEC
    a, b1, b2 = ({"prefill|L8192|C1": {0: v}} for v in (100.0, 99.0, 100.5))
    e = gate.endpoint_verdict(spec, "prefill", [a, b1, b2, a], [(0, 1), (3, 2)])
    d = [math.log(0.99), math.log(1.005)]
    pooled = (3 * 2 * 0.011 ** 2 + statistics.variance(d)) / 4
    assert e["half_width_pct"] == pytest.approx(100 * gate.t_quantile(0.10, 4) * math.sqrt(pooled / 2), abs=0.01)


def test_foreign_requests_and_too_few_blocks_are_inconclusive(tmp_path):
    blocks = abba(tmp_path)
    rng = random.Random(9)
    blocks[1] = ("B", receipt(tmp_path / "b1-dirty.jsonl", {}, rng, foreign=1))
    result = gate.verdict(gate.DEFAULT_SPEC, blocks)
    assert result["overall"] == "INCONCLUSIVE" and "foreign request" in result["endpoints"]["decode"]["why"]
    assert gate.verdict(gate.DEFAULT_SPEC, abba(tmp_path)[:2])["overall"] == "INCONCLUSIVE"


def test_a_missing_metric_is_inconclusive(tmp_path):
    blocks = abba(tmp_path)
    path = Path(blocks[2][1])
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    for row in rows:
        if row.get("kind") == "decode" and row["concurrency"] == 8:
            row["speculative_delta"] = None  # the counters could not be read
            break
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = gate.verdict(gate.DEFAULT_SPEC, blocks)
    assert result["endpoints"]["acceptance"]["verdict"] == "INCONCLUSIVE" and result["overall"] == "INCONCLUSIVE"
    for name in ("decode", "decode_c1", "step_c1"):  # step_c1 reads batch-1 cells only
        assert result["endpoints"][name]["verdict"] == "PASS", name


@pytest.mark.parametrize("change", [
    {"speculative_delta": True}, {"speculative_delta": "err"}, {"speculative_delta": []},
    {"acceptance_length": None}, {"acceptance_length": True}, {"acceptance_length": float("nan")},
    {"acceptance_length": 9.0},  # disagrees with the counters
    # each fault below keeps acceptance_length equal to 1 + accepted / drafts, so only that one invariant trips
    {"speculative_delta": {"accepted": 800.0, "drafts": 100.0, "rounds": 100.0, "draft_tokens": 700.0},
     "acceptance_length": 9.0},  # more accepted than proposed
    {"speculative_delta": {"accepted": 10.0, "drafts": 100.0, "rounds": 90.0, "draft_tokens": 700.0},
     "acceptance_length": 1.1},  # more draft rounds than rounds
    {"speculative_delta": {"accepted": 0.0, "drafts": 5.0, "rounds": 5.0, "draft_tokens": 0.0},
     "acceptance_length": 1.0},  # draft rounds that proposed no token
    {"speculative_delta": {"accepted": 10.5, "drafts": 100.0, "rounds": 100.0, "draft_tokens": 700.0},
     "acceptance_length": 1.105},  # not a whole count
    {"speculative_delta": {"accepted": 10.0, "drafts": 100.0, "rounds": 100.0}, "acceptance_length": 1.1},
    {"speculative_delta": {"accepted": True, "drafts": 100.0, "rounds": 100.0, "draft_tokens": 700.0},
     "acceptance_length": 1.01},
    {"speculative_delta": {"accepted": 10.0, "drafts": 0.0, "rounds": 100.0, "draft_tokens": 700.0},
     "acceptance_length": 1.1},
])
def test_counters_that_disagree_or_are_not_counts_make_acceptance_inconclusive(tmp_path, change):
    row = dict(decode_row("code", 0, 1, 40.0, 2.5, 20.0), **change)
    assert gate.counters(row) is None, change
    blocks = abba(tmp_path)
    def corrupt(rows):
        first = next(i for i, r in enumerate(rows) if r.get("kind") == "decode")
        rows[first] = dict(rows[first], **change)
        return rows
    edit(blocks[1][1], corrupt)
    assert gate.verdict(gate.DEFAULT_SPEC, blocks)["endpoints"]["acceptance"]["verdict"] == "INCONCLUSIVE"


@pytest.mark.parametrize("span", [None, 0, True, float("nan"), -1.0])
def test_a_bad_decode_time_makes_the_step_rate_inconclusive(tmp_path, span):
    blocks = abba(tmp_path)

    def bad(rows):
        row = next(r for r in rows if r.get("kind") == "decode" and r["concurrency"] == 1)
        row["requests"][0]["decode_span_s"] = span
        return rows
    edit(blocks[2][1], bad)
    assert gate.verdict(gate.DEFAULT_SPEC, blocks)["endpoints"]["step_c1"]["verdict"] == "INCONCLUSIVE"


def test_an_old_schema_two_spec_without_batch_one_decode_is_refused():
    old = dict(gate.DEFAULT_SPEC, schema=2)
    with pytest.raises(ValueError, match="schema"):
        gate.check_spec(old)


def test_a_direct_inject_that_zeroes_a_score_is_inconclusive_not_a_crash(tmp_path):
    result = gate.verdict(gate.DEFAULT_SPEC, abba(tmp_path), {"decode": -1.0})
    assert result["endpoints"]["decode"]["verdict"] == "INCONCLUSIVE" and result["overall"] == "INCONCLUSIVE"
    assert all(e["verdict"] == "-" for e in result["strata"].values())


def test_zero_accepted_drafts_is_a_valid_acceptance_of_one():
    sample = {"rates": [1.0], "span": 1.0, "accepted": 0.0, "drafts": 50.0, "rounds": 50.0}
    assert gate.pooled([sample]) == 1.0


def test_strata_are_reported_but_not_gated_by_default(tmp_path):
    result = gate.verdict(gate.DEFAULT_SPEC, abba(tmp_path))
    assert {"decode:code", "decode:prose", "decode:structured", "decode:C1", "acceptance:C8"} <= set(result["strata"])
    assert not any(":" in k for k in result["endpoints"])
    assert all(e["verdict"] == "-" and "lower_pct" not in e for e in result["strata"].values())  # effects only


def test_the_spec_is_frozen_by_its_digest_and_refuses_a_margin_below_the_floor(tmp_path):
    out = tmp_path / "spec.json"
    assert gate.main(["spec", "--out", str(out)]) == 0
    digest = gate.spec_digest(json.loads(out.read_text()))
    blocks = [f"{arm}{i}={path}" for i, (arm, path) in enumerate(abba(tmp_path))]
    assert gate.main(["verdict", "--spec", str(out), "--expect-sha256", digest, *blocks]) == 0
    with pytest.raises(SystemExit):
        gate.main(["verdict", "--spec", str(out), "--expect-sha256", "0" * 64, *blocks])
    with pytest.raises(ValueError, match="0.5%"):
        gate.check_spec(dict(gate.DEFAULT_SPEC, endpoints={"decode": dict(gate.DEFAULT_SPEC["endpoints"]["decode"],
                                                                          margin_pct=0.2)}))


@pytest.mark.parametrize(("change", "message"), [
    ({"schema": 1}, "schema"), ({"schema": True}, "schema"), ({"session_noise_max_ratio": 1}, "above 1"),
    ({"session_noise_max_ratio": float("inf")}, "above 1"),
    ({"endpoints": {"decode": {"score": "sequences", "margin_pct": 3.0, "noise_pct": 0.6, "noise_df": True,
                               "gated": True}}}, "noise_df"),
    ({"endpoints": {"decode": {"score": "sequences", "margin_pct": 3.0, "noise_pct": float("inf"), "noise_df": 7,
                               "gated": True}}}, "noise_pct"),
    ({"endpoints": {"decode": {"score": "median", "margin_pct": 3.0, "noise_pct": 0.6, "noise_df": 7,
                               "gated": True}}}, "score must be"),
    ({"endpoints": {"decode": {"score": "sequences", "margin_pct": 100.0, "noise_pct": 0.6, "noise_df": 7,
                               "gated": True}}}, "100%"),
    ({"endpoints": {"decode": {"score": "sequences", "concurrency": [], "margin_pct": 3.0, "noise_pct": 0.6,
                               "noise_df": 7, "gated": True}}}, "concurrency"),
])
def test_a_malformed_or_old_spec_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        gate.check_spec(dict(gate.DEFAULT_SPEC, **change))


def test_fewer_batch_one_reps_than_reps_is_inconclusive(tmp_path):
    assert "c1_reps is not a count of at least reps" in why(gate.verdict(gate.DEFAULT_SPEC, abba(tmp_path, c1_reps=1)))


@pytest.mark.parametrize("arms", ["A", "AB", "ABB", "ABA", "ABBAA"])
def test_an_incomplete_or_unbalanced_window_is_inconclusive_not_a_crash(tmp_path, arms):
    rng = random.Random(5)
    blocks = [(arm, receipt(tmp_path / f"{arm}{i}.jsonl", {}, rng)) for i, arm in enumerate(arms)]
    result = gate.verdict(gate.DEFAULT_SPEC, blocks)
    assert result["overall"] == "INCONCLUSIVE" and "arm order" in why(result)


def test_inject_refuses_a_fraction_that_would_zero_a_score(tmp_path):
    out = tmp_path / "spec.json"
    gate.main(["spec", "--out", str(out)])
    digest = gate.spec_digest(json.loads(out.read_text()))
    blocks = [f"{arm}{i}={path}" for i, (arm, path) in enumerate(abba(tmp_path))]
    for bad in ("decode=-1.0", "decode=-2", "nothing=-0.03"):
        with pytest.raises(SystemExit):
            gate.main(["verdict", "--spec", str(out), "--expect-sha256", digest, "--inject", bad, *blocks])


# --- the verdict refuses receipts that are not one registered experiment ---------------------------------

def drop(kind, rep=None, first_only=True):
    def change(rows):
        out, done = [], False
        for r in rows:
            if r.get("kind") == kind and (rep is None or r["rep"] == rep) and not (first_only and done):
                done = True
                continue
            out.append(r)
        return out
    return change


@pytest.mark.parametrize(("change", "message"), [
    (drop("decode"), "full registered matrix"),
    (lambda rows: [r for r in rows if not (r.get("kind") == "decode" and r["rep"] == 4)], "full registered matrix"),

    (drop("prefill", rep=2, first_only=False), "full registered matrix"),
    (lambda rows: [rows[0], dict(rows[1], skipped="above the server cap"), *rows[2:]], "skipped"),
    (lambda rows: rows + [rows[1]], "recorded twice"),
    (lambda rows: [dict(r, foreign_requests=None) if r.get("kind") == "decode" else r for r in rows],
     "contamination not checked"),
    (lambda rows: [{k: v for k, v in r.items() if k != "foreign_requests"} for r in rows], "contamination not checked"),
    (lambda rows: [dict(r, manifest=dict(r["manifest"], decode_budget=200)) if "manifest" in r else r for r in rows],
     "workload differs"),
    (lambda rows: [dict(r, requests=[dict(q, input_sha256=sha("other")) for q in r["requests"]]) if "requests" in r
                   else r for r in rows], "prompts differ"),
    (lambda rows: [dict(r, requests=[dict(q, input_sha256=None) for q in r["requests"]]) if "requests" in r else r
                   for r in rows], "no prompt sha256"),
    (lambda rows: [dict(r, foreign_requests=False) if r.get("kind") == "decode" else r for r in rows],
     "contamination not checked"),
    (lambda rows: [dict(r, requests=[dict(q, decode_tok_s=True) for q in r["requests"]]) if r.get("kind") == "decode"
                   else r for r in rows], "missing, partial"),
])
def test_a_block_that_breaks_the_design_is_inconclusive(tmp_path, change, message):
    blocks = abba(tmp_path)
    edit(blocks[2][1], change)
    assert message in why(gate.verdict(gate.DEFAULT_SPEC, blocks))


def test_a_partial_cell_is_inconclusive(tmp_path):
    blocks = abba(tmp_path)

    def partial(rows):
        for r in rows:
            if r.get("kind") == "decode" and r["concurrency"] == 4:
                r["requests"][3]["decode_tok_s"] = None  # one of four requests failed
                break
        return rows
    edit(blocks[1][1], partial)
    assert "missing, partial" in why(gate.verdict(gate.DEFAULT_SPEC, blocks))


@pytest.mark.parametrize("order", ["AABB", "ABAB", "BAAB"])
def test_blocks_out_of_the_registered_order_are_inconclusive(tmp_path, order):
    paths = [p for _, p in abba(tmp_path)]
    assert "arm order" in why(gate.verdict(gate.DEFAULT_SPEC, list(zip(order, paths, strict=True))))


def test_the_same_receipt_or_window_twice_is_inconclusive(tmp_path):
    blocks = abba(tmp_path)
    assert "twice" in why(gate.verdict(gate.DEFAULT_SPEC, [*blocks[:3], ("A", blocks[0][1])]))
    edit(blocks[3][1], lambda rows: [dict(r, manifest=dict(r["manifest"], window="lil-a1")) if "manifest" in r else r
                                     for r in rows])
    assert "manifest window missing, malformed or repeated" in why(gate.verdict(gate.DEFAULT_SPEC, blocks))


def test_two_receipts_of_one_server_start_are_inconclusive(tmp_path):
    blocks = abba(tmp_path)
    first = json.loads(Path(blocks[1][1]).read_text().splitlines()[0])["manifest"]["server_start"]
    edit(blocks[2][1], lambda rows: [dict(r, manifest=dict(r["manifest"], server_start=first))
                                     if "manifest" in r else r for r in rows])
    assert "server_start missing, malformed or repeated" in why(gate.verdict(gate.DEFAULT_SPEC, blocks))
    for bad in ("", "boot:1", ["x"]):
        edit(blocks[2][1], lambda rows, bad=bad: [dict(r, manifest=dict(r["manifest"], server_start=bad))
                                                  if "manifest" in r else r for r in rows])
        assert "server_start missing, malformed" in why(gate.verdict(gate.DEFAULT_SPEC, blocks))


def test_a_design_is_never_extended_after_the_numbers(tmp_path):
    rng = random.Random(4)
    paths = [receipt(tmp_path / f"{n}.jsonl", {}, rng) for n in ("a1", "b1", "b2", "a2", "a3", "b3", "b4", "a4")]
    eight = list(zip("ABBAABBA", paths, strict=True))
    assert "arm order ABBAABBA is not the registered ABBA" in why(gate.verdict(gate.DEFAULT_SPEC, eight))
    registered = gate.verdict(dict(gate.DEFAULT_SPEC, design="ABBAABBA"), eight)
    assert all("effect_pct" in e for e in registered["endpoints"].values())
    assert "arm order ABBA is not" in why(gate.verdict(dict(gate.DEFAULT_SPEC, design="ABBAABBA"), eight[:4]))


def test_block_scores_and_bounds_are_the_registered_arithmetic():
    spec = gate.DEFAULT_SPEC
    cells = {"prefill|L8192|C1": {0: 30.0, 1: 50.0}, "prefill|L8192|C8": {0: 10.0}}
    expected = math.exp((0.55 * math.log(40) + 0.1 * math.log(10)) / 0.65)
    assert gate.block_score(spec, cells) == pytest.approx(expected)
    flat = {"prefill|L8192|C1": {0: 100.0}}
    down = {"prefill|L8192|C1": {0: 98.0}}
    e = gate.endpoint_verdict(spec, "prefill", [flat, down, down, flat], [(0, 1), (3, 2)])
    # the pairs agree exactly: pooled pair variance 3 * 2 sigma^2 / (3 + 1), over n = 2 pairs, t with 4 df
    half = gate.t_quantile(0.10, 4) * math.sqrt(3 * 2 * 0.011 ** 2 / 4 / 2)
    assert e["effect_pct"] == pytest.approx(-2.0) and e["half_width_pct"] == pytest.approx(100 * half, abs=0.01)
    assert e["verdict"] == "INCONCLUSIVE" and e["lower_pct"] < -2 < e["upper_pct"]
    assert gate.t_quantile(0.10, 200) == gate.t_quantile(0.10, 30)


def test_acceptance_is_token_weighted_and_step_rate_is_rounds_per_decode_second():
    a = {"rates": [10.0], "span": 10.0, "accepted": 300.0, "drafts": 100.0, "rounds": 100.0}  # 10 rounds/s
    b = {"rates": [40.0, 40.0], "span": 20.0, "accepted": 100.0, "drafts": 300.0, "rounds": 300.0}  # 15 rounds/s
    assert gate.pooled([a, b]) == pytest.approx(1 + 400 / 400)  # not the mean of 4.0 and 1.33
    assert gate.round_rate([a, b]) == pytest.approx(400 / 30)  # not the mean of 10 and 15 (12.5)
    assert gate.sequences([a, b]) == pytest.approx(math.exp((math.log(10) + 2 * math.log(40)) / 3))
    for broken in ({"accepted": True}, {"drafts": 0}, {"accepted": -1.0}, {"accepted": None}):
        assert gate.pooled([a, dict(b, **broken)]) is None, broken
    assert gate.round_rate([a, dict(b, span=None)]) is None and gate.sequences([a, dict(b, rates=None)]) is None


def test_an_unregistered_concurrency_or_an_empty_gate_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no registered weight"):
        gate.verdict(dict(gate.DEFAULT_SPEC, weights={"concurrency": {"1": 1}}), abba(tmp_path))
    ungated = {k: dict(v, gated=False) for k, v in gate.DEFAULT_SPEC["endpoints"].items()}
    with pytest.raises(ValueError, match="gates no endpoint"):
        gate.check_spec(dict(gate.DEFAULT_SPEC, endpoints=ungated))
    with pytest.raises(ValueError, match="balanced"):
        gate.check_spec(dict(gate.DEFAULT_SPEC, design="ABB"))


WIDE_SPEC = dict(gate.DEFAULT_SPEC, endpoints=dict(gate.DEFAULT_SPEC["endpoints"], decode_c16={
    "score": "aggregate", "concurrency": [16], "margin_pct": 3.0, "noise_pct": 2.0, "noise_df": 1,
    "min_gain_pct": 15.0, "gated": True}))


@pytest.mark.parametrize(("gain", "verdict", "overall"), [(1.5, "PASS", "ADOPT-OK"), (1.05, "INCONCLUSIVE", "INCONCLUSIVE"),
                                                          (0.8, "REGRESSION", "REVERT")])
def test_a_wide_batch_must_clear_its_registered_gain(tmp_path, gain, verdict, overall):
    result = gate.verdict(WIDE_SPEC, abba(tmp_path, {"aggregate": gain}, block_noise=0.001, wide=(16,)))
    e = result["endpoints"]["decode_c16"]
    assert e["verdict"] == verdict and result["overall"] == overall, e
    assert result["endpoints"]["decode"]["verdict"] == "PASS"
    assert result["endpoints"]["decode"]["cells"] == len(TASKS) * len(CONCURRENCY)  # the wide cells stay out
    assert e["cells"] == len(TASKS) and "gain > +15.0%" in gate.markdown(result)


def test_wide_batches_must_match_between_blocks_and_be_complete(tmp_path):
    blocks = abba(tmp_path, wide=(16,))
    edit(blocks[3][1], lambda rows: [r for r in rows if not (r.get("concurrency") == 16 and r.get("rep") == 0)])
    assert "full registered matrix" in why(gate.verdict(WIDE_SPEC, blocks))
    blocks = abba(tmp_path, wide=(16,))
    edit(blocks[1][1], lambda rows: [dict(r, manifest=dict(r["manifest"], wide_concurrency=[12])) if "manifest" in r
                                     else r for r in rows])
    assert "wide_concurrency" in why(gate.verdict(WIDE_SPEC, blocks))
    assert "above the matrix" in why(gate.verdict(gate.DEFAULT_SPEC, abba(tmp_path, wide=(8,))))
    assert "above the matrix" in why(gate.verdict(gate.DEFAULT_SPEC, abba(tmp_path, wide=(3,))))
    with pytest.raises(ValueError, match="min_gain_pct"):
        gate.check_spec(dict(WIDE_SPEC, endpoints=dict(WIDE_SPEC["endpoints"], decode_c16=dict(
            WIDE_SPEC["endpoints"]["decode_c16"], min_gain_pct=0))))


def test_a_wide_endpoint_needs_every_registered_size_and_shows_its_gain_when_it_cannot_judge(tmp_path):
    spec = dict(WIDE_SPEC, endpoints=dict(WIDE_SPEC["endpoints"], decode_c16=dict(
        WIDE_SPEC["endpoints"]["decode_c16"], concurrency=[12, 16])))
    result = gate.verdict(spec, abba(tmp_path, {"aggregate": 1.5}, wide=(16,)))
    e = result["endpoints"]["decode_c16"]
    assert e["verdict"] == "INCONCLUSIVE" and "no batch of 12" in e["why"] and result["overall"] == "INCONCLUSIVE"
    assert result["endpoints"]["decode"]["verdict"] == "PASS"  # the other endpoints are still judged
    assert "gain > +15.0%" in gate.markdown(result)


def test_an_aggregate_rate_that_the_tokens_and_wall_clock_do_not_give_is_not_scored(tmp_path):
    blocks = abba(tmp_path, wide=(16,))
    edit(blocks[1][1], lambda rows: [dict(r, aggregate_tok_s=r["aggregate_tok_s"] * 1.5) if r.get("concurrency") == 16
                                     else r for r in rows])
    e = gate.verdict(WIDE_SPEC, blocks)["endpoints"]["decode_c16"]
    assert e["verdict"] == "INCONCLUSIVE" and "missing, partial" in e["why"]


def test_malformed_sizes_give_inconclusive_never_a_crash(tmp_path):
    spec = dict(WIDE_SPEC, endpoints=dict(WIDE_SPEC["endpoints"], decode_c16=dict(
        WIDE_SPEC["endpoints"]["decode_c16"], concurrency=None)))
    assert gate.verdict(spec, abba(tmp_path, wide=(16,)))["endpoints"]["decode_c16"]["verdict"] == "INCONCLUSIVE"  # null: the matrix, which has no aggregate
    for change in ({"wide_concurrency": None}, {"concurrency": [1, "2", 4, 8]}):
        blocks = abba(tmp_path, wide=(16,))
        for _, path in blocks:
            edit(path, lambda rows, c=change: [dict(r, manifest=dict(r["manifest"], **c)) if "manifest" in r else r
                                               for r in rows])
        assert gate.verdict(WIDE_SPEC, blocks)["endpoints"]["decode_c16"]["verdict"] == "INCONCLUSIVE"
    blocks = abba(tmp_path, wide=(16,))
    edit(blocks[2][1], lambda rows: [dict(r, requests=[dict(q, completion_tokens=511.5) for q in r["requests"]],
                                          aggregate_tok_s=511.5 * 16 / r["wall_s"]) if r.get("concurrency") == 16
                                     else r for r in rows])
    assert "missing, partial" in gate.verdict(WIDE_SPEC, blocks)["endpoints"]["decode_c16"]["why"]


def test_concurrency_strata_follow_the_endpoint_sizes(tmp_path):
    spec = dict(WIDE_SPEC, strata=dict(WIDE_SPEC.get("strata", {}), decode_c16=["concurrency"]))
    result = gate.verdict(spec, abba(tmp_path, {"aggregate": 1.5}, wide=(16,)))
    assert [k for k in result["strata"] if k.startswith("decode_c16:")] == ["decode_c16:C16"]


def test_a_measured_effect_at_the_margin_never_passes(tmp_path):
    for name, endpoint in gate.DEFAULT_SPEC["endpoints"].items():
        margin = endpoint["margin_pct"] / 100
        (tmp_path / name).mkdir()
        result = gate.verdict(gate.DEFAULT_SPEC, abba(tmp_path / name, block_noise=0, rep_noise=0),
                              {name: -margin})
        assert result["endpoints"][name]["verdict"] != "PASS", (name, result["endpoints"][name])


def test_the_verdict_cli_needs_the_registered_digest(tmp_path):
    out = tmp_path / "spec.json"
    gate.main(["spec", "--out", str(out)])
    with pytest.raises(SystemExit):
        gate.main(["verdict", "--spec", str(out), *[f"{a}{i}={p}" for i, (a, p) in enumerate(abba(tmp_path))]])
    with pytest.raises(FileExistsError):
        gate.main(["spec", "--out", str(out)])


# --- bench.py against a fake Flare with counters --------------------------------------------------------

class FakeFlare:
    """Answers the routes bench.py and smoke.py use; counts requests like flare_http_requests_total."""

    def __init__(self, foreign_every=0, honour_choice=True, fault=None):
        self.requests = 0
        self.fault = fault  # one way to get a tool-calling check subtly wrong
        self.foreign_every = foreign_every
        self.honour_choice = honour_choice
        self.lock = threading.Lock()

    def metrics(self):
        with self.lock:
            n = self.requests
        return (f'flare_http_requests_total{{api="chat"}} {n}\nflare_http_requests_total{{api="completions"}} 0\n'
                f"flare_accepted_draft_tokens_total {n * 6}\nflare_verification_draft_tokens_total {n * 8}\n"
                f"flare_draft_request_rounds_total {n * 4}\nflare_verification_request_rounds_total {n * 5}\n"
                f'flare_speculative_gpu_nanoseconds_total{{batch="1",width="8"}} {n * 9_000_000}\n'
                f'flare_speculative_rounds_total{{batch="1",width="8"}} {n * 3}\n')

    def count(self):
        with self.lock:
            self.requests += 1
            if self.foreign_every and self.requests % self.foreign_every == 0:
                self.requests += 1  # somebody else's request

    def chat(self, body):
        """A non-streamed chat reply for smoke.py's tool-calling slice."""
        names = [t["function"]["name"] for t in body.get("tools", [])]
        choice = body.get("tool_choice")
        content = body["messages"][-1]["content"]

        def call(name, city="Oslo"):
            made = {"id": f"c-{name}-{city}", "type": "function",
                    "function": {"name": name, "arguments": json.dumps({"city": city})}}
            if self.fault == "untyped":
                del made["type"]
            if self.fault == "no_id":
                made["id"] = ""
            return made

        if self.fault == "informational" and (body.get("parallel_tool_calls") or body["reasoning_effort"] == "high"):
            return {"content": "No."}

        if body["messages"][-1]["role"] == "tool":
            degrees = "7" if self.fault == "unsigned" else body["messages"][-1]["content"]
            return {"content": f"It is {degrees} degrees in Oslo."}
        if body.get("response_format"):
            return {"content": json.dumps({"name": "Aurora", "crew": 40, "ports": ["Oslo", "Lima", "Kobe"]})}
        if isinstance(choice, dict) and self.honour_choice:
            city = "Oslo" if "Oslo" in content else "Lima"
            if self.fault == "city":
                city = {"Oslo": "Lima", "Lima": "Oslo"}[city]
            return {"content": "", "tool_calls": [call(choice["function"]["name"], city)]}
        if choice == "required" and self.honour_choice:
            return {"content": "", "tool_calls": [call("delete_files" if self.fault == "undeclared" else names[0])]}
        if "both cities" in content:
            return {"content": "", "tool_calls": [call(names[0], "Oslo"), call(names[0], "Lima")]}
        if names and ("temperature" in content or "Lima" in content):
            return {"content": "", "tool_calls": [call(names[0])]}
        return {"content": "391" if "17*23" in content else "Hello."}

    def serve(self):
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, data, kind="application/json"):
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/metrics":
                    return self.send(fake.metrics().encode(), "text/plain")
                return self.send(json.dumps({"data": [{"id": "m", "max_model_len": 1048576}]}).encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.count()
                if not body.get("stream"):
                    finish = "length" if fake.fault == "length" else "stop"
                    reply = {"choices": [{"message": fake.chat(body), "finish_reason": finish}], "usage": {}}
                    return self.send(json.dumps(reply).encode())
                prompt = len(body["prompt"]) if "prompt" in body else 20
                if fake.fault == "short" and prompt > 16:  # a later rung loses a token
                    prompt -= 1
                if fake.fault == "stall":
                    time.sleep(2)
                cached = 1 if fake.fault == "cached" else 0
                usage = {"prompt_tokens": prompt, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": cached}}
                key = "text" if "prompt" in body else "delta"
                chunks = [{"choices": [{key: "a" if key == "text" else {"content": "1, 2, 3, "}}]},
                          {"choices": [{key: "b" if key == "text" else {"content": "4, 5"}, "finish_reason": "length"}]},
                          {"choices": [], "usage": usage}]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for chunk in chunks:
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server, f"http://127.0.0.1:{server.server_address[1]}"


def tokenizer(tmp_path):
    words = ["".join(chr(97 + (i // 26 ** k) % 26) for k in range(4)) for i in range(400)]
    vocab = {"Ġ" + w: i for i, w in enumerate(words)}
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps({"model": {"vocab": vocab}, "added_tokens": []}))
    return path


def run_bench(tmp_path, base, name, monkeypatch, *extra):
    sys.path.insert(0, str(WINDOW))
    try:
        bench = load(WINDOW / "bench.py")
    finally:
        sys.path.remove(str(WINDOW))
    monkeypatch.setattr(bench, "server_start", lambda pid: f"{uuid.uuid5(uuid.NAMESPACE_URL, name)}:1")  # a restart per block
    out = tmp_path / name.split(".")[0] / name  # its own folder: the window label
    monkeypatch.setattr(sys, "argv", ["bench.py", "--base", base, "--tokenizer", str(tokenizer(tmp_path)), "--out",
                                      str(out), "--model", "m", "--reps", "2", "--lengths", "16,32", "--concurrency",
                                      "1,2", "--decode-tokens", "4", "--slot-cap", "2", "--warmup", "full", *extra])
    bench.main()
    return out


def test_bench_records_cells_the_gate_reads(tmp_path, monkeypatch):
    fake = FakeFlare()
    server, base = fake.serve()
    try:
        files = [run_bench(tmp_path, base, f"{n}.jsonl", monkeypatch) for n in ("a1", "b1", "b2", "a2")]
    finally:
        server.shutdown()
    rows = [json.loads(x) for x in files[0].read_text().splitlines()[1:]]
    decode = [r for r in rows if r["kind"] == "decode"]
    assert {r["task"] for r in decode} == {"prose", "code", "structured", "math", "explain", "edit"}
    assert {r["sampler"] for r in decode} == {"deepseek"}
    assert all(r["foreign_requests"] == 0 for r in rows) and "head" in rows[0]["context"]
    assert decode[0]["acceptance_length"] == pytest.approx(1 + 6 / 4) and decode[0]["gpu_ms_per_round"] == pytest.approx(3)
    blocks = list(zip("ABBA", map(str, files), strict=True))
    result = gate.verdict(gate.DEFAULT_SPEC, blocks)
    assert set(result["endpoints"]) == set(ENDPOINTS) and not result["failed_cells"]
    assert sum(1 for r in decode if r["concurrency"] == 1) == 6 * 8  # six tasks, the default 8 batch-1 reps
    assert all("effect_pct" in e for e in result["endpoints"].values()), result["endpoints"]


def test_bench_wide_batches_are_decode_only_every_rep_and_scored_by_aggregate(tmp_path, monkeypatch):
    fake = FakeFlare()
    server, base = fake.serve()
    try:
        files = [run_bench(tmp_path, base, f"{n}.jsonl", monkeypatch, "--wide-concurrency", "3")
                 for n in ("a1", "b1", "b2", "a2")]
    finally:
        server.shutdown()
    lines = [json.loads(x) for x in files[0].read_text().splitlines()]
    assert lines[0]["manifest"]["wide_concurrency"] == [3]
    wide = [r for r in lines[1:] if r.get("concurrency") == 3]
    assert {r["kind"] for r in wide} == {"decode"} and {r["rep"] for r in wide} == {0, 1} and len(wide) == 12
    assert all(len(r["requests"]) == 3 and r["aggregate_tok_s"] > 0 for r in wide)
    spec = dict(WIDE_SPEC, endpoints=dict(WIDE_SPEC["endpoints"], decode_c16=dict(
        WIDE_SPEC["endpoints"]["decode_c16"], concurrency=[3])))
    result = gate.verdict(spec, list(zip("ABBA", map(str, files), strict=True)))
    assert not result["failed_cells"] and "effect_pct" in result["endpoints"]["decode_c16"], result["endpoints"]


@pytest.mark.parametrize("wide", ["2", "0", "x", "3,3", "3,", ",3"])
def test_bench_refuses_a_wide_batch_inside_the_matrix_or_not_a_size(tmp_path, monkeypatch, wide):
    with pytest.raises(SystemExit):
        run_bench(tmp_path, "http://127.0.0.1:9", "bad.jsonl", monkeypatch, "--wide-concurrency", wide)


def test_bench_counts_requests_nobody_in_the_bench_sent(tmp_path, monkeypatch):
    fake = FakeFlare(foreign_every=5)
    server, base = fake.serve()
    try:
        out = run_bench(tmp_path, base, "dirty.jsonl", monkeypatch)
    finally:
        server.shutdown()
    rows = [json.loads(x) for x in out.read_text().splitlines()[1:]]
    assert any(r["foreign_requests"] > 0 for r in rows)
    failed = gate.read_block(out)["failed"]
    assert failed and "foreign request" in failed[0]


# --- smoke.py's tool-calling slice -------------------------------------------------------------------------

@pytest.mark.parametrize(("honour", "failing"), [(True, set()), (False, {"dsml_named_choice", "dsml_required_choice"})])
def test_dsml_slice_counts_each_check_over_its_trials(tmp_path, honour, failing):
    fake = FakeFlare(honour_choice=honour)
    server, base = fake.serve()
    try:
        smoke = load(WINDOW / "smoke.py")
        results = smoke.run(base, "m", dsml_trials=3)
    finally:
        server.shutdown()
    summary = smoke.summary(results)
    for name in ("dsml_round_trip", "dsml_named_choice", "dsml_required_choice", "dsml_json_schema", "dsml_parallel"):
        assert summary[name] == ("0/3" if name in failing else "3/3"), (name, summary)
    assert summary["dsml_round_trip_thinking"] == "1/1"
    required_failed = {r["name"].split("#")[0] for r in results if r["required"] and not r["passed"]}
    assert {n for n in required_failed if n.startswith("dsml_")} == failing


def test_the_schema_check_rejects_extra_keys_wrong_types_and_missing_keys():
    smoke = load(WINDOW / "smoke.py")
    good = {"name": "A", "crew": 3, "ports": ["x", "y", "z"]}
    assert smoke.conforms(good, smoke.SHIP) and smoke.conforms(dict(good, crew=40.0), smoke.SHIP)
    assert not smoke.conforms(dict(good, crew=40.5), smoke.SHIP)
    assert not smoke.conforms(dict(good, ports=["x"]), smoke.SHIP)
    assert not smoke.conforms(dict(good, name=" "), smoke.SHIP)
    assert not smoke.conforms(dict(good, extra=1), smoke.SHIP)
    assert not smoke.conforms(dict(good, crew="3"), smoke.SHIP)
    assert not smoke.conforms(dict(good, crew=True), smoke.SHIP)
    assert not smoke.conforms({"name": "A", "crew": 3}, smoke.SHIP)


@pytest.mark.parametrize(("fault", "check"), [("unsigned", "dsml_round_trip"), ("city", "dsml_named_choice"),
                                              ("undeclared", "dsml_required_choice"), ("length", "dsml_json_schema")])
def test_dsml_checks_fail_a_call_or_answer_that_is_subtly_wrong(fault, check):
    fake = FakeFlare(fault=fault)
    server, base = fake.serve()
    try:
        summary = load(WINDOW / "smoke.py").summary(load(WINDOW / "smoke.py").run(base, "m", dsml_trials=1))
    finally:
        server.shutdown()
    assert summary[check] == "0/1", summary


def test_smoke_cli_passes_a_conforming_server_and_refuses_negative_trials(tmp_path, monkeypatch):
    smoke = load(WINDOW / "smoke.py")
    fake = FakeFlare()
    server, base = fake.serve()
    try:
        monkeypatch.setattr(sys, "argv", ["smoke.py", "--base", base, "--model", "m", "--out", str(tmp_path / "s.json"),
                                          "--dsml-trials", "2"])
        assert smoke.main() == 0, json.loads((tmp_path / "s.json").read_text())["summary"]
        monkeypatch.setattr(sys, "argv", ["smoke.py", "--base", base, "--model", "m", "--out", str(tmp_path / "n.json"),
                                          "--dsml-trials", "-1"])
        with pytest.raises(SystemExit):
            smoke.main()
    finally:
        server.shutdown()
    assert not (tmp_path / "n.json").exists()


@pytest.mark.parametrize("args", ["--help", "--dsml-trials 0", "--dsml-trials -3", "--dsml-trials 2 --out /tmp/x",
                                  "--base http://elsewhere --dsml-trials 2"])
def test_the_smoke_command_takes_only_a_trial_count_and_never_marks_a_pass_otherwise(tmp_path, args):
    from tests.test_recovery import bash
    r = bash(tmp_path, f"need_window() {{ :; }}; cmd_smoke {args}")
    assert r.returncode != 0 and "smoke takes nothing or --dsml-trials N" in r.stderr
    assert not list(tmp_path.rglob("smoke-ok"))


@pytest.mark.parametrize(("answer", "ok"), [
    ("It is -7°C.", True), ("The temperature is -7.", True), ("The temperature is minus seven.", True),
    ("It is -7.0 degrees.", True), ("It is \u22127 degrees", True), ("It is -7.5°C.", False), ("It is 7 degrees.", False),
    ("It is -70 degrees.", False), ("It is 17.7 degrees.", False)])
def test_the_round_trip_accepts_a_signed_seven_and_nothing_else(answer, ok):
    assert bool(load(WINDOW / "smoke.py").MINUS_SEVEN.search(answer)) is ok


@pytest.mark.parametrize("fault", ["untyped", "no_id"])
def test_a_call_without_a_type_or_an_id_fails(fault):
    fake = FakeFlare(fault=fault)
    server, base = fake.serve()
    try:
        summary = load(WINDOW / "smoke.py").summary(load(WINDOW / "smoke.py").run(base, "m", dsml_trials=1))
    finally:
        server.shutdown()
    assert summary["dsml_named_choice"] == summary["dsml_required_choice"] == "0/1", summary


def test_informational_checks_never_fail_the_smoke(tmp_path, monkeypatch):
    smoke = load(WINDOW / "smoke.py")
    fake = FakeFlare(fault="informational")
    server, base = fake.serve()
    try:
        monkeypatch.setattr(sys, "argv", ["smoke.py", "--base", base, "--model", "m", "--out", str(tmp_path / "s.json"),
                                          "--dsml-trials", "1"])
        assert smoke.main() == 0
    finally:
        server.shutdown()
    summary = json.loads((tmp_path / "s.json").read_text())["summary"]
    assert summary["dsml_parallel"] == "0/1" and summary["dsml_named_choice_thinking"] == "0/1", summary


@pytest.mark.parametrize("args", ["--out /tmp/x", "--lengths 8192", "--sampler all", "--warmup", "--window w"])
def test_the_bench_command_passes_on_only_sampler_and_warmup(tmp_path, args):
    from tests.test_recovery import bash, calls
    r = bash(tmp_path, f"need_window() {{ die never; }}; cmd_bench {args}")
    assert r.returncode != 0 and "bench" in r.stderr and "never" not in r.stderr
    assert "bench" not in calls(tmp_path)


def test_the_bench_command_names_the_window_in_the_receipt(tmp_path):
    from tests.test_recovery import GATE, bash
    r = bash(tmp_path, GATE + 'KIT=$R/fakekit; mkdir -p "$KIT"; /usr/bin/python3() { printf "%s\\n" "$@" > "$TMP/argv"; }; '
                              'cmd_bench --sampler both --warmup basic')
    assert r.returncode == 0, r.stderr
    argv = (tmp_path / "argv").read_text().split("\n")
    assert argv[argv.index("--window") + 1] == "lil-20261227T100000Z"
    assert argv[-5:-1] == ["--sampler", "both", "--warmup", "basic"]


def test_the_bench_command_names_rank_0s_process_for_the_server_start(tmp_path):
    from tests.test_recovery import GATE, bash
    r = bash(tmp_path, GATE + 'KIT=$R/fakekit; mkdir -p "$KIT"; /usr/bin/python3() { printf "%s\\n" "$@" > "$TMP/argv"; }; '
                              'systemctl() { [[ $* == *"dsv41-lil-r0.service -p MainPID"* ]] && echo 4242; true; }; cmd_bench')
    assert r.returncode == 0, r.stderr
    argv = (tmp_path / "argv").read_text().split("\n")
    assert argv[argv.index("--server-pid") + 1] == "4242"


def test_server_start_reads_only_the_named_process():
    sys.path.insert(0, str(WINDOW))
    try:
        bench = load(WINDOW / "bench.py")
    finally:
        sys.path.remove(str(WINDOW))
    assert bench.server_start(None) is None and bench.server_start(0) is None
    import os
    assert bench.server_start(os.getpid()) is None  # a python process, not flare


def run_ladder(tmp_path, base, *extra, out=None):
    sys.path.insert(0, str(WINDOW))
    try:
        ladder = load(WINDOW / "ladder.py")
        out = out or tmp_path / "ladder.jsonl"
        code = ladder.main(["--base", base, "--tokenizer", str(tokenizer(tmp_path)), "--model", "m", "--out", str(out),
                            "--nonce", "n", *extra])
    finally:
        sys.path.remove(str(WINDOW))
    return code, [json.loads(x) for x in out.read_text().splitlines()]


@pytest.mark.parametrize(("fault", "extra", "code", "rungs"), [
    (None, (), 0, 3), ("cached", (), 1, 1), ("short", (), 1, 2), ("stall", ("--deadline-s", "0.5"), 1, 1)])
def test_ladder_checks_every_rung_cold_and_stops_at_the_first_failure(tmp_path, fault, extra, code, rungs):
    fake = FakeFlare(fault=fault)
    server, base = fake.serve()
    try:
        got, rows = run_ladder(tmp_path, base, "--lengths", "16,32,64", *extra)
    finally:
        server.shutdown()
    assert got == code
    assert [r["length"] for r in rows] == [16, 32, 64][:rungs]
    assert [r["passed"] for r in rows] == [True] * (rungs - code) + [False] * code
    assert all(r["prompt_tokens"] == r["length"] and r["cached_tokens"] == 0 for r in rows if r["passed"])
    assert len({r["input_sha256"] for r in rows}) == rungs


@pytest.mark.parametrize("extra", [("--lengths", "16,16"), ("--lengths", "32,16"), ("--deadline-s", "0")])
def test_ladder_refuses_bad_arguments_and_an_existing_receipt(tmp_path, extra):
    with pytest.raises(SystemExit):
        run_ladder(tmp_path, "http://127.0.0.1:9", *extra)
    old = tmp_path / "old.jsonl"
    old.write_text("")
    with pytest.raises(SystemExit):
        run_ladder(tmp_path, "http://127.0.0.1:9", out=old)
