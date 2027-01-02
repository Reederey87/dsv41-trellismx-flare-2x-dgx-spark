"""P0-9 (the supervisor keeps the server's metrics) and P0-8 (the session bench), with their two report tools."""

from __future__ import annotations

import gzip
import http.server
import importlib.util
import json
import sys
import threading
from pathlib import Path

import pytest

from tests.test_recovery import GATE, ROOT, WINDOW, bash, calls
from tests.test_wave_d import GNU, SUP

LABEL = "lil-20261230T000000Z"
CURL = 'curl() { call curl "$@"; [[ -z ${CURL_RC:-} ]] || return "$CURL_RC"; echo "flare_uptime_seconds $((++N))"; }; N=0; '
STATE = GNU + f'LABEL={LABEL}; STATE=$R/windows/$LABEL; mkdir -p "$STATE"; echo $LABEL > "$LABEL_FILE"; ' + CURL


def load(path: Path):
    sys.path.insert(0, str(WINDOW))
    try:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(WINDOW))


def copies(tmp_path):
    return sorted(p.name.split("Z", 1)[1] for p in (tmp_path / "windows" / LABEL / "metrics").glob("*.gz"))


# --- P0-9: save_metrics ---------------------------------------------------------------------------------

def test_every_scrape_replaces_the_last_one_and_a_copy_is_kept_every_five_minutes(tmp_path):
    r = bash(tmp_path, STATE + "save_metrics; save_metrics; save_metrics")
    assert r.returncode == 0, r.stderr
    state = tmp_path / "windows" / LABEL
    assert (state / "metrics-last.prom").read_text() == "flare_uptime_seconds 3\n"
    assert copies(tmp_path) == [".prom.gz"]  # one, not three
    r = bash(tmp_path, STATE + 'touch -t 202001010000 "$STATE/metrics/.last"; sleep 1; command sleep 1; save_metrics')
    assert r.returncode == 0 and len(copies(tmp_path)) == 2
    assert not list(state.glob(".metrics.*"))  # no partial file is left


def test_a_tagged_scrape_is_always_kept(tmp_path):
    r = bash(tmp_path, STATE + "save_metrics; save_metrics stop")
    assert r.returncode == 0, r.stderr
    assert copies(tmp_path) == ["-stop.prom.gz", ".prom.gz"]


def test_a_failed_scrape_keeps_the_last_good_one(tmp_path):
    r = bash(tmp_path, STATE + "save_metrics; CURL_RC=28; if save_metrics; then echo saved; else echo failed; fi")
    assert r.stdout.strip() == "failed"
    state = tmp_path / "windows" / LABEL
    assert (state / "metrics-last.prom").read_text() == "flare_uptime_seconds 1\n" and not list(state.glob(".metrics.*"))


def test_the_supervisor_saves_metrics_and_a_failing_scrape_is_never_a_health_signal(tmp_path):
    r = bash(tmp_path, SUP + CURL + f"cmd_supervise {LABEL}", CURL_RC="28", ROUNDS="20")
    assert r.returncode == 0, r.stderr
    assert not any(c.startswith("abort") for c in calls(tmp_path)) and "/health" not in r.stderr
    assert sum(c.startswith("curl") for c in calls(tmp_path)) == 20
    assert "-m 2 " in next(c for c in calls(tmp_path) if c.startswith("curl"))  # bounded


def test_the_supervisor_stops_a_dead_server_before_it_scrapes(tmp_path):
    r = bash(tmp_path, SUP + CURL + f"cmd_supervise {LABEL}", RANK_DOWN="2")
    log = calls(tmp_path)
    assert r.returncode == 0 and log[-1].startswith("abort candidate-down")
    assert not any(c.startswith("curl") for c in log)  # no scrape while anything is down


@pytest.mark.parametrize(("reason", "scraped"), [
    ("manual", True), ("night", True), ("experiment-begin", True),
    ("abort-deadline", False), ("watchdog-orphaned-restore", False), ("fence-marker-failed", False)])
def test_only_a_planned_stop_waits_for_a_last_scrape(tmp_path, reason, scraped):
    body = STATE + ('save_metrics() { call "save $*"; }; stop_candidate() { call stopped; }; ingress_close() { :; }; '
                    'release_cache() { :; }; unit_state() { echo inactive; }; systemctl() { :; }; experiment_failed() { :; }; ')
    r = bash(tmp_path, body + f"restore_locked {reason}")
    assert r.returncode == 0, r.stderr
    log = [c for c in calls(tmp_path) if c in ("save stop", "stopped")]
    assert log == (["save stop", "stopped"] if scraped else ["stopped"])


def test_a_bench_is_marked_by_a_scrape_on_each_side(tmp_path):
    body = GATE + ('KIT=$R/fakekit; mkdir -p "$KIT"; save_metrics() { call "save $*"; }; '
                   '/usr/bin/python3() { call "python $1"; }; ')
    for command, script in (("cmd_bench", "bench.py"), ("cmd_sessions", "sessions.py")):
        r = bash(tmp_path, body + command)
        assert r.returncode == 0, r.stderr
        log = [c.replace(str(tmp_path), "") for c in calls(tmp_path) if c.startswith(("save", "python"))][-3:]
        assert log == ["save bench-begin", f"python /fakekit/{script}", "save bench-end"]


def test_a_bench_that_cannot_be_marked_does_not_start(tmp_path):
    body = GATE + 'KIT=$R/fakekit; mkdir -p "$KIT"; save_metrics() { return 1; }; /usr/bin/python3() { call ran; }; '
    r = bash(tmp_path, body + "cmd_sessions")
    assert r.returncode == 1 and "no metrics at the start" in r.stderr and "ran" not in calls(tmp_path)


def test_a_manual_scrape_cannot_look_like_a_bench(tmp_path):
    r = bash(tmp_path, STATE + "cmd_metrics restart-bench-end")
    assert r.returncode == 1 and not copies(tmp_path)


def test_scrapes_take_turns_and_the_supervisor_skips_its_own(tmp_path):
    busy = 'flock() { call "flock $*"; return 1; }; '
    r = bash(tmp_path, STATE + busy + "save_metrics || echo skipped; save_metrics stop || echo failed")
    assert r.stdout.split() == ["skipped", "failed"] and "metrics-last.prom" not in {p.name for p in (tmp_path / "windows" / LABEL).iterdir()}
    assert [c for c in calls(tmp_path) if c.startswith(("flock", "curl"))] == ["flock -n 5", "flock -w 3 5"]


def test_a_copy_holds_its_own_scrape_even_when_another_one_lands_first(tmp_path):
    other = 'gzip() { echo other > "$STATE/metrics-last.prom"; command gzip "$@"; }; '
    r = bash(tmp_path, STATE + other + "save_metrics bench-end")
    assert r.returncode == 0, r.stderr
    copy = next((tmp_path / "windows" / LABEL / "metrics").glob("*.gz"))
    assert gzip.decompress(copy.read_bytes()) == b"flare_uptime_seconds 1\n"


def test_sessions_refuses_an_open_gate(tmp_path):
    r = bash(tmp_path, GATE + 'echo l > "$R/state/listening"; cmd_sessions')
    assert r.returncode == 1 and "client gate is open" in r.stderr


def test_the_start_lines_keep_the_cache_plan_and_the_rails_only(tmp_path):
    log = tmp_path / "rank-0.log"
    log.write_text("[ PENDING  ] Plan cache.  0.0s\n[    OK    ] Plan cache.  31175 KV pages  0.0s\n"
                   "[    OK    ] Load weights.  95.3 GiB\n[    OK    ] Connect RoCE transport.  2 rails per peer  0.1s\n")
    r = bash(tmp_path, f'start_lines "{log}"')
    assert r.stdout.splitlines() == ["[    OK    ] Plan cache.  31175 KV pages  0.0s",
                                     "[    OK    ] Connect RoCE transport.  2 rails per peer  0.1s"]


# --- tools/traffic.py -----------------------------------------------------------------------------------

def prom(requests, batch1=90, batch2=10, start=1000):
    return (f"process_start_time_seconds {start}\nprocess_cpu_seconds_total {requests}\nflare_request_prompt_tokens_count {requests}\nflare_request_prompt_tokens_sum {requests * 200000}\n"
            f"flare_request_generated_tokens_sum {requests * 2000}\nflare_cache_lookup_tokens_total {requests * 200000}\n"
            f"flare_cache_reused_tokens_total {requests * 190000}\nflare_time_to_first_token_seconds_sum {requests * 1.5}\n"
            f"flare_request_decode_seconds_sum {requests * 30}\nflare_request_e2e_seconds_sum {requests * 32}\n"
            f"flare_accepted_draft_tokens_total {requests * 26}\nflare_draft_request_rounds_total {requests * 10}\n"
            f'flare_speculative_rounds_total{{batch="1",width="8"}} {requests * batch1}\n'
            f'flare_speculative_rounds_total{{batch="2",width="8"}} {requests * batch2}\n')


def window(tmp_path, *marks, last=100, last_start=1000):
    folder = tmp_path / "lil-w"
    (folder / "metrics").mkdir(parents=True)
    (folder / "metrics-last.prom").write_text(prom(last, start=last_start))
    for i, (tag, n) in enumerate(marks):
        (folder / "metrics" / f"20270102T00000{i}Z-{tag}.prom.gz").write_bytes(gzip.compress(prom(n).encode()))
    return folder


def test_traffic_takes_the_benches_out(tmp_path, monkeypatch, capsys):
    folder = window(tmp_path, ("bench-begin", 10), ("bench-end", 40), ("bench-begin", 50), ("bench-end", 60))
    monkeypatch.setattr(sys, "argv", ["traffic.py", str(folder)])
    assert load(ROOT / "tools" / "traffic.py").main() == 0
    line = capsys.readouterr().out.splitlines()[-1]
    assert line.startswith("| lil-w | 60 | 200K | 95.0% | 2000 | 1.50 s | 30.0 s (93.8%) | 3.60 | 90.0% |")


def test_traffic_counts_every_server_start_of_a_window(tmp_path, monkeypatch, capsys):
    traffic = load(ROOT / "tools" / "traffic.py")
    folder = window(tmp_path, ("bench-begin", 10), ("bench-end", 40), ("stop", 50), last=70, last_start=2000)
    monkeypatch.setattr(sys, "argv", ["traffic.py", str(folder)])
    assert traffic.main() == 0  # 10 + 10 + 70: the second server counted more than the first, and still starts from zero
    assert capsys.readouterr().out.splitlines()[-1].startswith("| lil-w | 90 | 200K | 95.0% |")
    (folder / "metrics-last.prom").write_text(prom(45))  # an older last scrape of the same server adds nothing
    assert traffic.main() == 0 and "| lil-w | 20 |" in capsys.readouterr().out
    (folder / "metrics" / "20270102T000009Z-bench-begin.prom.gz").write_bytes(gzip.compress(prom(60).encode()))
    (folder / "metrics" / "20270102T000010Z-bench-end.prom.gz").write_bytes(gzip.compress(prom(5, start=2000).encode()))
    assert traffic.main() == 1 and "restarted during the bench" in capsys.readouterr().err


@pytest.mark.parametrize("marks", [[("bench-begin", 10)], [("bench-end", 10)], [("bench-begin", 1), ("bench-begin", 2)]])
def test_traffic_skips_a_window_whose_bench_cannot_be_taken_out(tmp_path, monkeypatch, capsys, marks):
    monkeypatch.setattr(sys, "argv", ["traffic.py", str(window(tmp_path, *marks))])
    assert load(ROOT / "tools" / "traffic.py").main() == 1
    captured = capsys.readouterr()
    assert "skipped" in captured.err and "| lil-w" not in captured.out


# --- P0-8: sessions.py against a server with a real prefix cache ------------------------------------------

class CacheServer:
    """Streams like Flare with token ids and times, and keeps an LRU of whole prompts per cache_salt (1 token = 1 word)."""

    def __init__(self, pool):
        self.pool, self.cache, self.bodies, self.reset, self.clock, self.evicted = pool, {}, [], 0, 0, 0
        self.lock, self.start = threading.Lock(), 1000

    def answer(self, body):
        with self.lock:
            words = " ".join(m["content"] for m in body["messages"]).split()
            old = self.cache.pop(body["cache_salt"], [])
            cached = len(old) if words[:len(old)] == old else 0
            self.cache[body["cache_salt"]] = words
            while sum(map(len, self.cache.values())) > self.pool and len(self.cache) > 1:
                self.cache.pop(next(iter(self.cache)))
                self.evicted += 1
            self.bodies.append(body)
            self.clock += 1_000_000_000
            return len(words), cached, self.clock

    def serve(self):
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, data, kind="application/json"):
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.reply((f"process_start_time_seconds {fake.start}\nflare_total_kv_tokens {fake.pool}\nflare_snapshot_evictions_total {fake.evicted}\n"
                            "flare_requests_failed_total 0\n").encode(), "text/plain")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/v1/cache/reset":
                    fake.reset += 1
                    fake.cache.clear()
                    return self.reply(b'{"reset": true}')
                prompt, cached, clock = fake.answer(body)
                n = 60 if body["max_tokens"] > 1000 else min(body["max_tokens"], 6)  # a live stream outlives a cold prompt
                chunks = [{"choices": [{"index": 0, "delta": {"content": "x"}}], "performance": {"ingress_ns": clock}}]
                chunks += [{"choices": [{"index": 0, "delta": {}, "token_ids": [7],
                                         "token_timestamps_ns": [clock + (i // 2 + 1) * 50_000_000]}]} for i in range(n)]
                chunks += [{"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},
                           {"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": n,
                                                     "prompt_tokens_details": {"cached_tokens": cached}}}]
                self.reply("".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n",
                           "text/event-stream")

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server, f"http://127.0.0.1:{server.server_address[1]}"


def run_sessions(tmp_path, monkeypatch, name, pool=5000, *extra):
    fake = CacheServer(pool)
    server, base = fake.serve()
    sessions = load(WINDOW / "sessions.py")
    out = tmp_path / f"{name}.jsonl"
    monkeypatch.setattr(sys, "argv", ["sessions.py", "--base", base, "--model", "m", "--out", str(out), "--scale", "0.01",
                                      "--reps", "1", *extra])
    try:
        sessions.main()
    finally:
        server.shutdown()
        server.server_close()
    return fake, [json.loads(line) for line in out.read_text().splitlines()], out


def test_sessions_measures_reuse_and_loses_old_sessions_once_they_no_longer_fit(tmp_path, monkeypatch):
    fake, rows, _ = run_sessions(tmp_path, monkeypatch, "a", 24000)
    assert fake.reset == 3 and rows[-1]["kind"] == "end"
    rows = rows[1:]  # without the manifest
    warm = [r for r in rows if r["kind"] == "warm"]
    assert [r["turn"] for r in warm] == [0, 1, 2, 3, 4, 5] * 3
    assert all(r["cached_tokens"] == 0 for r in warm if r["turn"] == 0)
    assert all(r["cached_tokens"] > 0.5 * r["prompt_tokens"] for r in warm if r["turn"] > 0)
    assert warm[1]["pauses"] == {"rounds": 2, "p50_ms": 50.0, "p99_ms": 50.0, "max_ms": 50.0}
    back = [r for r in rows if r["kind"] == "return"]
    assert all(r["kept"] for r in back if r["level"] == 0.6)
    full = [r for r in back if r["level"] == 1.4]
    assert len(full) == 8 and not all(r["kept"] for r in full) and any(r["kept"] for r in full)
    assert [r["age"] for r in full] == sorted(r["age"] for r in full)  # newest first
    assert len({r["session"] for r in back}) == len(back)  # nobody comes back twice
    levels = [r for r in rows if r["kind"] == "level"]
    assert levels[-1]["counters"]["flare_snapshot_evictions_total"] > 0


def test_sessions_sends_the_same_prompts_every_run_with_a_fresh_salt(tmp_path, monkeypatch):
    one, _, _ = run_sessions(tmp_path, monkeypatch, "a", 5000, "--parts", "warm")
    two, _, _ = run_sessions(tmp_path, monkeypatch, "b", 5000, "--parts", "warm")
    assert [b["messages"] for b in one.bodies] == [b["messages"] for b in two.bodies]
    assert not {b["cache_salt"] for b in one.bodies} & {b["cache_salt"] for b in two.bodies}
    fixed = [run_sessions(tmp_path, monkeypatch, n, 5000, "--parts", "warm", "--salt", "s")[0] for n in ("c", "d")]
    assert [b["cache_salt"] for b in fixed[0].bodies] == [b["cache_salt"] for b in fixed[1].bodies]


def test_sessions_never_empties_the_cache_of_another_server(tmp_path, monkeypatch):
    plain = CacheServer.answer

    def restarts(self, body):
        self.start = 2000
        return plain(self, body)
    monkeypatch.setattr(CacheServer, "answer", restarts)
    with pytest.raises(SystemExit, match="restarted"):
        run_sessions(tmp_path, monkeypatch, "a", 5000, "--parts", "warm,fill")
    rows = [json.loads(line) for line in (tmp_path / "a.jsonl").read_text().splitlines()]
    assert not any(r.get("part") == "fill" for r in rows)


def test_pauses_count_rounds_and_only_the_gaps_inside_the_cold_prompt():
    sessions = load(WINDOW / "sessions.py")
    ms = 1_000_000
    # Flare stamps every token on its own, so the tokens of one round are microseconds apart.
    times = [0, 900, 50 * ms, 50 * ms + 2000, 100 * ms, 600 * ms, 650 * ms]  # one long gap, while the cold prompt is read
    assert sessions.pauses(times)["max_ms"] == 500 and sessions.pauses(times)["rounds"] == 4
    assert sessions.pauses(times, end=100 * ms)["max_ms"] == 50
    assert sessions.pauses(times, 120 * ms, 590 * ms) == {"rounds": 1, "p50_ms": 500, "p99_ms": 500, "max_ms": 500}
    assert sessions.pauses([5], None, None) is None


def test_session_compare_shows_the_change_next_to_the_spread(tmp_path, monkeypatch, capsys):
    files = [run_sessions(tmp_path, monkeypatch, n)[2] for n in ("a1", "b1", "a2")]
    compare = load(ROOT / "tools" / "session_compare.py")
    capsys.readouterr()
    assert compare.main([f"A1={files[0]}", f"B1={files[1]}", f"A2={files[2]}"]) == 0
    out = capsys.readouterr().out
    line = next(x for x in out.splitlines() if x.startswith("| return at 140% full: reused %"))
    assert line.endswith("| +0.00 | 0.00 |")  # the same server behaves the same: no change, no spread
    files[0].write_text("\n".join(files[0].read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match="did not finish"):
        compare.main([f"A1={files[0]}"])
    with pytest.raises(ValueError, match="different settings"):
        compare.main([f"A1={files[1]}", f"B1={run_sessions(tmp_path, monkeypatch, 'b2', 5000, '--parts', 'warm')[2]}"])
    files[1].write_text(files[1].read_text().replace('"covered": true', '"covered": false'))
    with pytest.raises(ValueError, match="did not last"):
        compare.main([f"A1={files[1]}"])
