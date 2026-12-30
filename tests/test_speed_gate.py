"""The speed gate (TODO P1-2) and the tool-calling smoke slice (M-4): bench receipts from a fake Flare server go
through tools/speed_gate.py end to end; synthetic ABBA receipts check the verdict rules."""

from __future__ import annotations

import http.server
import importlib.util
import json
import random
import sys
import threading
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

def receipt(path: Path, scale: dict, rng: random.Random, block_noise=0.003, rep_noise=0.005, foreign=0, reps=3):
    """One bench file: every prefill and decode cell, with block-level and rep-level noise."""
    block = {k: 1 + rng.gauss(0, block_noise) for k in ("prefill", "decode", "acceptance")}
    rows = [{"manifest": {"schema": 1}}]
    for rep in range(reps):
        for conc in (1, 2, 4, 8):
            for length in (8192, 32768):
                value = 2000 * scale.get("prefill", 1) * block["prefill"] * (1 + rng.gauss(0, rep_noise))
                rows.append({"kind": "prefill", "rep": rep, "concurrency": conc, "length": length,
                             "foreign_requests": foreign, "requests": [{"prefill_tok_s": value}] * conc})
            for task in ("prose", "code", "structured"):
                rate = 40 / conc ** 0.3 * scale.get("decode", 1) * block["decode"] * (1 + rng.gauss(0, rep_noise))
                accept = 2.5 * scale.get("acceptance", 1) * block["acceptance"] * (1 + rng.gauss(0, rep_noise))
                rows.append({"kind": "decode", "task": task, "sampler": "deepseek", "rep": rep, "concurrency": conc,
                             "foreign_requests": 0, "acceptance_length": accept,
                             "requests": [{"decode_tok_s": rate}] * conc})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def abba(tmp_path, scale_b=None, seed=1, **kw):
    rng = random.Random(seed)
    scale_b = scale_b or {}
    return [("A", receipt(tmp_path / "a1.jsonl", {}, rng, **kw)), ("B", receipt(tmp_path / "b1.jsonl", scale_b, rng, **kw)),
            ("B", receipt(tmp_path / "b2.jsonl", scale_b, rng, **kw)), ("A", receipt(tmp_path / "a2.jsonl", {}, rng, **kw))]


@pytest.mark.parametrize("seed", range(5))
def test_an_unchanged_arm_passes_in_a_session_as_quiet_as_registered(tmp_path, seed):
    result = gate.verdict(gate.DEFAULT_SPEC, abba(tmp_path, seed=seed, block_noise=0.001))
    assert result["overall"] == "ADOPT-OK", result["endpoints"]
    assert all(e["noise_source"] == "registered" for e in result["endpoints"].values())


@pytest.mark.parametrize(("inject", "endpoint"), [({"decode": -0.03}, "decode"), ({"prefill": -0.02}, "prefill"),
                                                  ({"acceptance": -0.03}, "acceptance")])
@pytest.mark.parametrize("seed", range(5))
def test_an_injected_regression_at_the_margin_never_passes(tmp_path, inject, endpoint, seed):
    result = gate.verdict(gate.DEFAULT_SPEC, abba(tmp_path, seed=seed), inject)
    assert result["endpoints"][endpoint]["verdict"] != "PASS"
    assert result["overall"] != "ADOPT-OK"


def test_a_large_regression_reverts(tmp_path):
    result = gate.verdict(gate.DEFAULT_SPEC, abba(tmp_path, {"decode": 0.9}))
    assert result["endpoints"]["decode"]["verdict"] == "REGRESSION" and result["overall"] == "REVERT"
    assert result["endpoints"]["decode"]["effect_pct"] == pytest.approx(-10, abs=1)


def test_pairs_that_disagree_widen_the_interval_past_the_registered_noise(tmp_path):
    rng = random.Random(3)
    blocks = [("A", receipt(tmp_path / "a1.jsonl", {}, rng, block_noise=0)),
              ("B", receipt(tmp_path / "b1.jsonl", {"decode": 0.94}, rng, block_noise=0)),
              ("B", receipt(tmp_path / "b2.jsonl", {"decode": 1.03}, rng, block_noise=0)),
              ("A", receipt(tmp_path / "a2.jsonl", {}, rng, block_noise=0))]
    decode = gate.verdict(gate.DEFAULT_SPEC, blocks)["endpoints"]["decode"]
    assert decode["verdict"] == "INCONCLUSIVE" and decode["noise_source"] == "session"
    assert decode["per_pair_pct"][0] < -5 < 2 < decode["per_pair_pct"][1]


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
        if row.get("kind") == "decode":
            row["acceptance_length"] = None
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = gate.verdict(gate.DEFAULT_SPEC, blocks)
    assert result["endpoints"]["acceptance"]["verdict"] == "INCONCLUSIVE" and result["overall"] == "INCONCLUSIVE"


def test_strata_are_reported_but_not_gated_by_default(tmp_path):
    result = gate.verdict(gate.DEFAULT_SPEC, abba(tmp_path))
    assert {"decode:code", "decode:prose", "decode:structured"} <= set(result["strata"])
    assert not any(k.startswith("decode:") for k in result["endpoints"])


def test_the_spec_is_frozen_by_its_digest_and_refuses_a_margin_below_the_floor(tmp_path):
    out = tmp_path / "spec.json"
    assert gate.main(["spec", "--out", str(out)]) == 0
    digest = gate.spec_digest(json.loads(out.read_text()))
    blocks = [f"{arm}{i}={path}" for i, (arm, path) in enumerate(abba(tmp_path))]
    assert gate.main(["verdict", "--spec", str(out), "--expect-sha256", digest, *blocks]) == 0
    with pytest.raises(SystemExit):
        gate.main(["verdict", "--spec", str(out), "--expect-sha256", "0" * 64, *blocks])
    with pytest.raises(ValueError, match="0.5%"):
        gate.check_spec(dict(gate.DEFAULT_SPEC, endpoints={"decode": {"metric": "d", "margin_pct": 0.2, "gated": True}}))


# --- bench.py against a fake Flare with counters --------------------------------------------------------

class FakeFlare:
    """Answers the routes bench.py and smoke.py use; counts requests like flare_http_requests_total."""

    def __init__(self, foreign_every=0, honour_choice=True):
        self.requests = 0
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
            return {"id": f"c-{name}-{city}", "type": "function",
                    "function": {"name": name, "arguments": json.dumps({"city": city})}}

        if body["messages"][-1]["role"] == "tool":
            return {"content": f"It is {body['messages'][-1]['content']} degrees in Oslo."}
        if body.get("response_format"):
            return {"content": json.dumps({"name": "Aurora", "crew": 40, "ports": ["Oslo", "Lima", "Kobe"]})}
        if isinstance(choice, dict) and self.honour_choice:
            return {"content": "", "tool_calls": [call(choice["function"]["name"], "Lima")]}
        if choice == "required" and self.honour_choice:
            return {"content": "", "tool_calls": [call(names[0])]}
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
                    message = fake.chat(body)
                    return self.send(json.dumps({"choices": [{"message": message}], "usage": {}}).encode())
                prompt = len(body["prompt"]) if "prompt" in body else 20
                usage = {"prompt_tokens": prompt, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 0}}
                key = "text" if "prompt" in body else "delta"
                chunks = [{"choices": [{key: "a" if key == "text" else {"content": "a"}}]},
                          {"choices": [{key: "b" if key == "text" else {"content": "b"}, "finish_reason": "length"}]},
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


def run_bench(tmp_path, base, name, monkeypatch):
    sys.path.insert(0, str(WINDOW))
    try:
        bench = load(WINDOW / "bench.py")
    finally:
        sys.path.remove(str(WINDOW))
    out = tmp_path / name
    monkeypatch.setattr(sys, "argv", ["bench.py", "--base", base, "--tokenizer", str(tokenizer(tmp_path)), "--out",
                                      str(out), "--model", "m", "--reps", "2", "--lengths", "16,32", "--concurrency",
                                      "1,2", "--decode-tokens", "4", "--slot-cap", "2", "--warmup", "full"])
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
    assert {r["task"] for r in decode} == {"prose", "code", "structured"} and {r["sampler"] for r in decode} == {"deepseek"}
    assert all(r["foreign_requests"] == 0 for r in rows) and "head" in rows[0]["context"]
    assert decode[0]["acceptance_length"] == pytest.approx(1 + 6 / 4) and decode[0]["gpu_ms_per_round"] == pytest.approx(3)
    blocks = list(zip("ABBA", map(str, files), strict=True))
    result = gate.verdict(gate.DEFAULT_SPEC, blocks)
    assert set(result["endpoints"]) == {"prefill", "decode", "acceptance"} and not result["failed_cells"]
    assert all("verdict" in e for e in result["endpoints"].values())


def test_bench_counts_requests_nobody_in_the_bench_sent(tmp_path, monkeypatch):
    fake = FakeFlare(foreign_every=5)
    server, base = fake.serve()
    try:
        out = run_bench(tmp_path, base, "dirty.jsonl", monkeypatch)
    finally:
        server.shutdown()
    rows = [json.loads(x) for x in out.read_text().splitlines()[1:]]
    assert any(r["foreign_requests"] > 0 for r in rows)
    _, _, failed = gate.cell_values(out)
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
    good = {"name": "A", "crew": 3, "ports": ["x"]}
    assert smoke.conforms(good, smoke.SHIP)
    assert not smoke.conforms(dict(good, extra=1), smoke.SHIP)
    assert not smoke.conforms(dict(good, crew="3"), smoke.SHIP)
    assert not smoke.conforms(dict(good, crew=True), smoke.SHIP)
    assert not smoke.conforms({"name": "A", "crew": 3}, smoke.SHIP)
