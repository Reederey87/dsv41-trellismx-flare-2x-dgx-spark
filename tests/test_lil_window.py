"""Mac-side checks for the LIL control window kit (windows/lil-gb10). Self-contained."""

from __future__ import annotations

import importlib.util
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

WINDOW = Path(__file__).resolve().parents[1] / "windows" / "lil-gb10"
GIB = 1 << 30


def load(name: str):
    sys.path.insert(0, str(WINDOW))
    try:
        spec = importlib.util.spec_from_file_location(f"lil_{name}", WINDOW / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(WINDOW))


def conf() -> dict[str, str]:
    values = {}
    for line in (WINDOW / "window.conf").read_text().splitlines():
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            values[key] = value.replace("$R", values.get("R", "$R"))
    return values


def render(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(WINDOW / "window.sh"), "render", *args], check=False, capture_output=True,
                          text=True)


def test_conf_is_isolated_from_other_trees_and_user_config():
    c = conf()
    assert c["R"] == "/home/nvidia/dsv41-flare"
    assert c["API_PORT"] != "8001" and c["RENDEZVOUS_PORT"] != "29800"
    assert c["BIN"].startswith(c["R"] + "/bin/flare-0.8.0/")
    assert "/v0.8.0/" in c["FLARE_URL"]
    # The release archive equals the published SHA256SUMS and GitHub asset digest; the executable is what it holds.
    assert c["FLARE_TGZ_SHA256"] == "9d862689009e7e6e60942f734ea4f3d4123cadeedc5d33c2795777a3c617d50e"
    assert c["FLARE_EXE_SHA256"] == "e1e1d1af44686f1b0ff7c3a75a5fd33b19fa412766805b3fa1c8d5e32aea9ea0"
    assert len(c["REVISION"]) == 40 and len(c["PUBLISHER_KEY_FPR"]) == 64
    assert "~" not in (WINDOW / "window.conf").read_text().replace("# ", "")
    assert c["RANK_MAX_S"] == "infinity" and int(c["DEADLINE_S"]) > int(c["DOWNLOAD_TIMEOUT_S"])
    assert len(c["FLARE_EXE_SHA256"]) == 64


CORE0 = "/home/nvidia/dsv41-flare/cores/models/x/v/model.safetensors"
CORE1 = "/home/nvidia/dsv41-flare/cores/models/x/v1/model.safetensors"


def test_render_pins_prestaged_tp2_and_everything():
    c = conf()
    for rank, core in (("0", CORE0), ("1", CORE1)):
        result = render(rank, core)
        assert result.returncode == 0, result.stderr
        argv = result.stdout.splitlines()
        assert argv[:5] == [c["BIN"], "run", core, "--rank", rank]
        assert "--prestaged" in argv and "--offline" in argv and "--verify-weights" in argv
        pairs = dict(itertools.pairwise(argv[5:]))
        assert pairs["--tensor-parallel"] == c["TENSOR_PARALLEL"] == "2"
        assert pairs["--deployment"] == c["DEPLOYMENT"]
        assert pairs["--config"] == f"{c['R']}/config.toml"
        assert pairs["--rendezvous"] == f"{c['HEAD_FABRIC']}:{c['RENDEZVOUS_PORT']}"
        assert pairs["--port"] == c["API_PORT"] and pairs["--host"] == "127.0.0.1"
        assert pairs["--memory-limit"] == c["MEMORY_LIMIT"] and pairs["--max-concurrency"] == c["MAX_CONCURRENCY"]
        assert pairs["--embedding-table-storage"] == "disk"
        assert pairs["--dangerously-accept-publisher"] == c["PUBLISHER_NS"]
        assert pairs["--dangerously-approve-key"] == c["PUBLISHER_KEY_FPR"]
        assert pairs["--core-cache"] == f"{c['R']}/cores" and pairs["--trust-store"] == f"{c['R']}/trust.toml"
        assert not any(a.startswith(("/home/nvidia/b12x", "~")) for a in argv)
    assert render("0", CORE0).stdout.splitlines()[5:] == render("1", CORE1).stdout.splitlines()[5:]


@pytest.mark.parametrize("args", [("0",), ("1",), ("0", "relative/model.safetensors"), ("2", CORE0), ()])
def test_render_rejects_bad_rank_or_core(args):
    result = render(*args)
    assert result.returncode != 0 and "FAIL" in result.stderr


def meminfo(avail_gib: float, swap_used_gib: float = 0) -> str:
    kb = 1024 * 1024
    return (f"MemTotal: {121 * kb} kB\nMemFree: {int(avail_gib * kb)} kB\nMemAvailable: {int(avail_gib * kb)} kB\n"
            f"SwapTotal: {16 * kb} kB\nSwapFree: {int((16 - swap_used_gib) * kb)} kB\n")


def test_memwatch_gate_kill_low_and_swap():
    mw = load("memwatch")
    gate = mw.Gate(kill_gib=4, abort_gib=6, samples=2)
    assert gate.observe(mw.parse(meminfo(10))) is None
    assert gate.observe(mw.parse(meminfo(5))) is None
    assert gate.observe(mw.parse(meminfo(10))) is None  # recovery resets the count
    assert gate.observe(mw.parse(meminfo(5))) is None
    assert gate.observe(mw.parse(meminfo(5))) == "memavailable-low"
    assert gate.lowest == pytest.approx(5 * GIB, rel=1e-3)
    assert mw.Gate(4, 6, 2).observe(mw.parse(meminfo(3.9))) == "memavailable-below-kill"  # one sample is enough
    gate = mw.Gate(4, 6, 2)
    assert gate.observe(mw.parse(meminfo(10, 1))) is None
    assert gate.observe(mw.parse(meminfo(10, 6))) == "swap-growth"


def test_memwatch_follower_counts_only_new_samples():
    mw = load("memwatch")
    now = [100.0]
    follower = mw.WorkerFollower("w", "/x", clock=lambda: now[0])
    assert follower.verdict(15) == (False, None)  # nothing yet, inside the grace period
    follower.feed('{"seq": 0, "avail_gib": 50, "breach": null}')
    assert follower.verdict(15) == (True, None)
    now[0] = 110
    follower.feed('{"seq": 0, "avail_gib": 50, "breach": null}')  # a repeated sample is not fresh
    assert follower.verdict(15) == (False, None)
    now[0] = 116
    assert follower.verdict(15) == (False, "worker-telemetry-lost")
    follower.feed("not json")
    follower.feed('{"seq": 1, "avail_gib": 3, "breach": "memavailable-below-kill"}')
    assert follower.verdict(15) == (False, "worker-memavailable-below-kill")


def test_memwatch_follower_lost_before_first_sample():
    mw = load("memwatch")
    now = [0.0]
    follower = mw.WorkerFollower("w", "/x", clock=lambda: now[0])
    now[0] = 16
    assert follower.verdict(15) == (False, "worker-telemetry-lost")


def test_memwatch_parse_rejects_incomplete():
    mw = load("memwatch")
    with pytest.raises(ValueError):
        mw.parse("MemTotal: 1 kB\n")


def test_release_cache_skips_symlinks(tmp_path):
    rc = load("release_cache")
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.bin").write_bytes(b"x" * 4096)
    (tmp_path / "y").write_bytes(b"y" * 10)
    os.symlink(tmp_path / "y", tmp_path / "a" / "link")
    result = rc.release([str(tmp_path)])
    assert result == {"files": 2, "bytes_advised": 4106, "fadvise": hasattr(os, "posix_fadvise"),
                      "data_deleted": False}


def test_release_cache_runs_from_stdin(tmp_path):
    (tmp_path / "f").write_bytes(b"z")
    source = (WINDOW / "release_cache.py").read_text()
    out = subprocess.run([sys.executable, "-", str(tmp_path)], input=source, capture_output=True, text=True,
                         check=True)
    assert json.loads(out.stdout)["files"] == 1


def test_bench_vocabulary_and_prompts_are_deterministic(tmp_path):
    bench = load("bench")
    vocab = {f"Ġword{chr(97 + i % 26)}{chr(97 + i // 26 % 26)}": i for i in range(400)}
    vocab["<special>"] = 400
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text(json.dumps({"model": {"vocab": vocab},
                                     "added_tokens": [{"id": 400, "special": True}]}))
    ids = bench.vocabulary(tokenizer)
    assert 400 not in ids and len(ids) == 400
    assert bench.prompt_ids(ids, 64, [1, "x"]) == bench.prompt_ids(ids, 64, [1, "x"])
    assert bench.prompt_ids(ids, 64, [1, "x"]) != bench.prompt_ids(ids, 64, [1, "y"])


def test_memwatch_kill_rank_reports_failure(monkeypatch):
    memwatch = load("memwatch")
    monkeypatch.setattr(memwatch.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1))
    assert memwatch.kill_rank("dsv41-lil-r0") is False
    monkeypatch.setattr(memwatch.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0))
    assert memwatch.kill_rank("dsv41-lil-r0") is True

    def boom(*a, **k):
        raise OSError("no systemctl")

    monkeypatch.setattr(memwatch.subprocess, "run", boom)
    assert memwatch.kill_rank("dsv41-lil-r0") is False


def test_conf_pins_the_adopted_warmind_package_as_one_set():
    # Production since 2026-12-31 (kit e2b25ebf566f). These values describe one package: changing any of
    # them means reviewing the whole set, not a one-field edit (TODO M-8 L5).
    c = conf()
    assert {k: c[k] for k in ("REPO", "REVISION", "PUBLISHER_NS", "PUBLISHER_FILE", "PUBLISHER_JSON_SHA256",
                              "PUBLISHER_KEY_FPR", "DEPLOYMENT", "MAX_CONCURRENCY")} == {
        "REPO": "aliasocracy/WARMIND-1214-BVT33-PAIR8K-DUO-v4.0-Flare-GB10-TP2",
        "REVISION": "1beb7a3de4228c8e2e61dc0ecb7de9a8e995e602",
        "PUBLISHER_NS": "aliasocracy",
        "PUBLISHER_FILE": "warmind-publisher.json",
        "PUBLISHER_JSON_SHA256": "78dc80427820fb40d5f045e37978f06f386e7c6125fa48243be3d8566e096a89",
        "PUBLISHER_KEY_FPR": "dc259b77079e483dca2e23214648330e383bfa25c159d0c57763b3189f4b52b2",
        "DEPLOYMENT": "gb10-tp2-cluster",
        "MAX_CONCURRENCY": "16",
    }


def test_conf_memory_and_supervisor_limits():
    c = conf()
    assert 5 <= float(c["KILL_MEMAVAIL_GIB"]) < float(c["ABORT_MEMAVAIL_GIB"])
    assert int(c["DISK_NEED_GB"]) >= 2 * 191
    assert "GLM_RETURN" not in c and "GLM_ROOT" not in c  # owner decision 2026-12-26: never load GLM (TODO M-1a)
    assert int(c["SUPERVISE_RANK_FAILS"]) >= 2 and int(c["SUPERVISE_HEALTH_FAILS"]) > int(c["SUPERVISE_RANK_FAILS"])
    usage = subprocess.run(["bash", str(WINDOW / "window.sh"), "no-such-command"], check=False,
                           capture_output=True, text=True).stderr
    assert "supervise LABEL" in usage and "keep" in usage


def test_bench_reads_server_cap(monkeypatch):
    bench = load("bench")

    class Reply:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, *a):
            return json.dumps(self.data).encode()

    two = {"data": [{"id": "other", "max_model_len": 5}, {"id": "m", "max_model_len": 109184}]}
    monkeypatch.setattr(bench.urllib.request, "urlopen", lambda *a, **k: Reply(two))
    assert bench.server_cap("http://x", "m") == 109184
    assert bench.server_cap("http://x", "missing") is None
    monkeypatch.setattr(bench.urllib.request, "urlopen", lambda *a, **k: Reply({"data": [{"id": "m"}]}))
    assert bench.server_cap("http://x", "m") is None


def test_watchdog_units_are_pinned_and_enabled_for_boot():
    out = subprocess.run(["bash", str(WINDOW / "window.sh"), "units"], check=True, capture_output=True,
                         text=True).stdout
    timer, service = out.split("\n\n[Unit]")
    c = conf()
    assert f"OnStartupSec={c['WATCHDOG_BOOT_S']}s" in timer
    assert f"OnUnitInactiveSec={c['WATCHDOG_EVERY_S']}s" in timer
    assert "WantedBy=timers.target" in timer and "Unit=dsv41-watchdog.service" in timer
    assert "Type=oneshot" in service and "Restart" not in service
    assert f"ExecStart=/bin/bash {WINDOW / 'window.sh'} watchdog" in service
    assert f"TimeoutStartSec={c['WATCHDOG_TIMEOUT_S']}s" in service
    # Closes run in their own units, so a check stays short; budgets are positive.
    assert 60 <= int(c["WATCHDOG_TIMEOUT_S"]) <= 900
    assert int(c["AUTO_STARTS_MAX"]) >= 1 and int(c["AUTO_CLOSE_RETRIES"]) >= 1


def test_serve_rejects_unknown_option():
    for args in (["--bench"], ["--auto", "extra"]):
        r = subprocess.run(["bash", str(WINDOW / "window.sh"), "serve", *args], check=False,
                           capture_output=True, text=True)
        assert r.returncode != 0 and "only --auto" in r.stderr


@pytest.mark.parametrize("args", [[], ["Bad", "lil-20261226T192228Z"], ["stale", "current"]])
def test_close_validates_reason_and_label(args):
    r = subprocess.run(["bash", str(WINDOW / "window.sh"), "close", *args], check=False, capture_output=True,
                       text=True)
    assert r.returncode != 0 and "reason and a window label" in r.stderr


def test_arm_refuses_a_checkout():
    r = subprocess.run(["bash", str(WINDOW / "window.sh"), "arm"], check=False, capture_output=True, text=True,
                       env={**os.environ, "HOME": "/nonexistent"})
    assert r.returncode != 0 and "staged kit" in r.stderr


def ledger_fn(tmp_path: Path, script: str) -> subprocess.CompletedProcess:
    """Run the controller's own ledger functions (extracted verbatim) against a temporary runtime tree."""
    src = (WINDOW / "window.sh").read_text()
    fns = []
    for name in ("auto_starts", "reserve_start", "append_line", "close_retries"):
        start = src.index(f"{name}() {{")
        fns.append(src[start:src.index("\n}\n", start) + 3])
    (tmp_path / "windows").mkdir(exist_ok=True)
    body = "set -euo pipefail\n" + "".join(fns) + script
    return subprocess.run(["bash", "-c", body], check=False, capture_output=True, text=True,
                          env={**os.environ, "R": str(tmp_path), "STATE": str(tmp_path / "state"),
                               "AUTO_START_WINDOW_S": "21600"})


def test_start_budget_counts_recent_future_and_malformed(tmp_path):
    import time
    now = int(time.time())
    (tmp_path / "windows").mkdir()
    (tmp_path / "windows" / "auto-starts").write_text(f"{now - 30000}\n{now - 100}\n{now + 5000}\ngarbage\n")
    assert ledger_fn(tmp_path, "auto_starts").stdout.strip() == "3"


def test_reserve_start_repairs_an_unterminated_line(tmp_path):
    import time
    now = int(time.time())
    (tmp_path / "windows").mkdir()
    (tmp_path / "windows" / "auto-starts").write_text(f"{now - 10}")  # no newline
    r = ledger_fn(tmp_path, "reserve_start >/dev/null && auto_starts")
    assert r.returncode == 0 and r.stdout.strip() == "2"
    assert (tmp_path / "windows" / "auto-starts").read_text().count("\n") == 2


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes through file modes")
def test_reserve_start_fails_closed_on_an_unwritable_ledger(tmp_path):
    (tmp_path / "windows").mkdir()
    ledger = tmp_path / "windows" / "auto-starts"
    ledger.write_text("")
    ledger.chmod(0o400)
    try:
        assert ledger_fn(tmp_path, "reserve_start").returncode != 0
    finally:
        ledger.chmod(0o600)


def test_close_retries_counts_lines_and_reads_missing_as_zero(tmp_path):
    assert ledger_fn(tmp_path, "close_retries").stdout.strip() == "0"
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "close-retries").write_text("1\n2\n")
    assert ledger_fn(tmp_path, "close_retries").stdout.strip() == "2"
