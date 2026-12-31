"""Wave D safety prerequisites: recovery restarts (TODO P0-1b), the attention funnel and start refund (P0-6),
bounded disk and logs (P0-7), the memory report (P1-13b), binary and config window safety (M-6) and the
control paths that had no tests (M-5). Same harness as test_recovery: window.sh is sourced, systemd, ssh and
the other node are shell functions."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pytest

from tests.test_recovery import FACTS, WINDOW, bash, calls

LINUX = pytest.mark.skipif(sys.platform != "linux", reason="needs GNU find -printf (CI runs on Linux)")

# GNU stat on macOS, so the same bodies run on a Mac and in CI.
GNU = r"""
if [[ $(uname) == Darwin ]]; then
stat() {
    [[ $1 == -c ]] || { command stat "$@"; return; }
    case $2 in %Y) command stat -f %m "$3" ;; %s) command stat -f %z "$3" ;; *) return 1 ;; esac
}
fi
"""


def load(name):
    spec = importlib.util.spec_from_file_location(name, WINDOW / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def age(path: Path, seconds: float) -> None:
    t = time.time() - seconds
    os.utime(path, (t, t))


# --- P0-1b: a recovery killed by a signal restarts; RestartForceExitStatus would stop the unit loading ---

def test_recovery_unit_restarts_after_a_signal_and_never_sets_restart_force(tmp_path):
    unit = bash(tmp_path, "recovery_service /k").stdout
    assert "Type=oneshot" in unit and "Restart=on-failure" in unit
    # systemd 255 refuses a oneshot unit with RestartForceExitStatus= (checked on spark1, 2026-12-30)
    assert "RestartForceExitStatus" not in unit and "SuccessExitStatus" not in unit


# --- P0-6: attention funnel ---------------------------------------------------------------------------

def test_attention_lines_are_kept_once_and_ordinary_lines_are_not(tmp_path):
    r = bash(tmp_path, 'log "ATTENTION: x"; log "ATTENTION: x"; log "plain progress"; '
                       'wd_note "ATTENTION: worker gone"; rc_note "window w a person must look"; true')
    assert r.returncode == 0, r.stderr
    lines = (tmp_path / "production" / "attention").read_text().splitlines()
    assert [line.split("] ", 1)[1] for line in lines] == [
        "ATTENTION: x", "watchdog: ATTENTION: worker gone", "recover: window w a person must look"]


def test_acknowledging_lets_an_ongoing_watchdog_fault_show_again(tmp_path):
    r = bash(tmp_path, 'wd_note "ATTENTION: worker gone"; cmd_attention ack; wd_note "ATTENTION: worker gone"; cmd_attention')
    assert r.returncode == 0, r.stderr
    assert r.stdout.rstrip().endswith("watchdog: ATTENTION: worker gone")


def test_attention_never_fails_its_caller(tmp_path):
    r = bash(tmp_path, 'ATTN=/nonexistent/dir/attention; log "ATTENTION: still logged"; echo survived')
    assert r.returncode == 0 and "survived" in r.stdout and "ATTENTION: still logged" in r.stderr


def test_attention_shows_then_acknowledges(tmp_path):
    r = bash(tmp_path, 'cmd_attention')
    assert "nothing needs attention" in r.stdout
    r = bash(tmp_path, 'log "ATTENTION: a"; cmd_attention; cmd_attention ack; cmd_attention')
    assert r.returncode == 0, r.stderr
    assert "ATTENTION: a" in r.stdout and r.stdout.rstrip().endswith("nothing needs attention")
    assert "ATTENTION: a" in (tmp_path / "production" / "attention.acked").read_text()


# --- P0-6: a kept, healthy automatic start gives its start back ---------------------------------------

REFUND = GNU + r"""
LABEL=lil-20261230T000000Z; STATE=$R/windows/$LABEL; mkdir -p "$STATE"
candidate_healthy() { [[ -z ${UNHEALTHY:-} ]]; }
"""
# The auto-start reader of kit 17a03c0f, the rollback kit: Wave D's ledger must stay readable by it.
LEGACY = r"""awk -v now="$(date +%s)" -v w=21600 '!/^[0-9]+$/ {c++; next} $1 + 0 > now - w {c++} END {print c + 0}' "$R/windows/auto-starts"
"""


def refund_setup(tmp_path, kept_ago, auto="second"):
    now = int(time.time())
    first, second = now - 5000, now - 2500
    (tmp_path / "windows").mkdir(exist_ok=True)
    (tmp_path / "windows" / "auto-starts").write_text(f"{first}\n{second}\n")
    state = tmp_path / "windows" / "lil-20261230T000000Z"
    state.mkdir(parents=True)
    (state / "kept").touch()
    if auto is not None:  # the watchdog reservation the window was launched with; "" for a recovery start
        (state / "auto").write_text({"second": f"{second}\n", "": "\n"}[auto])
    age(state / "kept", kept_ago)
    return first, second


def test_a_kept_healthy_automatic_start_is_refunded_once(tmp_path):
    first, second = refund_setup(tmp_path, kept_ago=1900)
    r = bash(tmp_path, REFUND + 'refund_start; auto_starts; refund_start; auto_starts; ' + LEGACY)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["1", "1", "1"]  # once only, and the rollback kit's reader agrees
    assert (tmp_path / "windows" / "auto-starts").read_text().splitlines() == [str(first)]
    assert (tmp_path / "windows" / "auto-starts.refunded").read_text().splitlines() == [str(second)]
    assert (tmp_path / "windows" / "lil-20261230T000000Z" / "refunded").exists()


def test_a_refund_interrupted_before_its_marker_never_refunds_another_start(tmp_path):
    first, second = refund_setup(tmp_path, kept_ago=1900)
    # The ledger line went and the audit was written, then the marker failed: the retry takes nothing more.
    (tmp_path / "windows" / "auto-starts").write_text(f"{first}\n")
    (tmp_path / "windows" / "auto-starts.refunded").write_text(f"{second}\n")
    r = bash(tmp_path, REFUND + 'refund_start; auto_starts')
    assert r.returncode == 0 and r.stdout.strip() == "1", r.stderr
    assert (tmp_path / "windows" / "auto-starts").read_text().splitlines() == [str(first)]


@pytest.mark.parametrize(("kept_ago", "auto", "env", "unhealthy_ago"), [
    (600, "second", {}, None),                  # kept for 10 min only
    (1900, None, {}, None),                     # opened by hand
    (1900, "", {}, None),                       # a recovery start: no watchdog reservation to give back
    (1900, "second", {"UNHEALTHY": "1"}, None),  # unhealthy now
    (1900, "second", {}, 600),                  # a failed health check 10 min ago restarts the clock
])
def test_no_refund_too_early_by_hand_for_recovery_or_while_unhealthy(tmp_path, kept_ago, auto, env, unhealthy_ago):
    refund_setup(tmp_path, kept_ago, auto)
    if unhealthy_ago is not None:
        bad = tmp_path / "windows" / "lil-20261230T000000Z" / "unhealthy"
        bad.touch()
        age(bad, unhealthy_ago)
    r = bash(tmp_path, REFUND + 'refund_start; auto_starts', **env)
    assert r.returncode == 0 and r.stdout.strip() == "2", r.stderr


def test_the_watchdog_launch_carries_its_reservation_into_the_window(tmp_path):
    r = bash(tmp_path, WD + "cmd_watchdog")
    assert r.returncode == 0, r.stderr
    ts = (tmp_path / "windows" / "auto-starts").read_text().split()[-1]
    assert any(c.startswith("systemd-run") and f"--setenv=DSV41_START={ts}" in c for c in calls(tmp_path))


def test_experiment_status_counts_attention_once_after_an_ack(tmp_path):
    r = bash(tmp_path, 'armed_kit() { return 1; }; unit_state() { echo inactive; }; log "ATTENTION: q"; '
                       'cmd_attention ack >/dev/null; cmd_experiment_status')
    assert "attention: 0 unacknowledged line(s)" in r.stdout


@pytest.mark.parametrize(("kept", "marked"), [(True, True), (False, False)])
def test_a_supervisor_starting_on_a_kept_window_restarts_the_refund_clock(tmp_path, kept, marked):
    # However it was restarted (the watchdog, or systemd's Restart=on-failure), it has no health history.
    r = bash(tmp_path, SUP + ('' if kept else 'rm "$S/kept"; ') + "ROUNDS=1 cmd_supervise lil-20261230T000000Z")
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "windows" / "lil-20261230T000000Z" / "unhealthy").exists() is marked


def test_experiment_status_prints_the_start_budget_and_attention(tmp_path):
    r = bash(tmp_path, 'armed_kit() { return 1; }; unit_state() { echo inactive; }; log "ATTENTION: q"; cmd_experiment_status')
    assert "automatic starts: 0 of 3 used in the last 6 h" in r.stdout and "attention: 1 unacknowledged" in r.stdout


# --- M-5: the watchdog's branches ------------------------------------------------------------------------

WD = FACTS + r"""
wd_note() { echo "$*"; }
launch_close() { echo "close $1"; }
present() { [[ " ${PRESENT:-} " == *" $1 "* ]]; }
closing() { return 1; }
lock_free() { return 0; }
unit_state() { case $2 in dsv41-lil-supervise.service) echo "${SUP_STATE:-inactive}" ;; *) echo "${UNIT_STATE:-inactive}" ;; esac; }
ingress_sync() { :; }
refund_start() { :; }
cap_logs() { :; }
mkwin() { local s=$R/windows/lil-20261230T000000Z; mkdir -p "$s"; echo lil-20261230T000000Z > "$LABEL_FILE"; for f in "$@"; do touch "$s/$f"; done; }
"""


@pytest.mark.parametrize(("setup", "env", "expect"), [
    ('mkwin restore-incomplete', {}, "close retry-incomplete"),
    ('mkwin restore-incomplete; printf "1\\n2\\n3\\n" > "$R/windows/lil-20261230T000000Z/close-retries"', {},
     "ATTENTION: window lil-20261230T000000Z is still not closed after 3 retries"),
    ('mkwin aborting', {}, "close orphaned-restore"),
    ('mkwin; window_boot() { echo earlier; }', {}, "close stale-after-reboot"),
    ('mkwin; window_boot() { echo unknown; }', {}, "ATTENTION: cannot tell when window"),
    ('mkwin auto; window_boot() { echo this; }', {}, "close automatic-start-died"),
    ('mkwin; window_boot() { echo this; }', {}, "was opened by hand in this boot"),
    ('mkwin kept; window_boot() { echo this; }', {"SUP_STATE": "active"}, "kept and supervised"),
    ('mkwin kept; window_boot() { echo this; }; cap_logs() { return 1; }', {"SUP_STATE": "active"},
     "kept and supervised: lil-20261230T000000Z; client gate inactive; ATTENTION: could not cap the logs"),
    ('mkwin kept; window_boot() { echo this; }', {"SUP_STATE": "unknown"},
     "ATTENTION: the state of the supervisor of lil-20261230T000000Z cannot be read"),
    ('mkwin kept; window_boot() { echo this; }', {}, "supervisor of lil-20261230T000000Z was down; restarted it"),
    ('', {"UNIT_STATE": "unknown"}, "ATTENTION: the state of dsv41-lil-serve.service cannot be read"),
    ('', {"PRESENT": "dsv41-lil-serve.service"}, "a serve is running"),
    ('printf "%s\\n" $(date +%s) $(date +%s) $(date +%s) > "$R/windows/auto-starts"', {}, "ATTENTION: 3 automatic starts"),
    ('NODE_CFG=other', {}, "ATTENTION: not starting: config.toml is not the one this kit installs"),
    ('', {}, "started serve --auto (automatic start 1 of 3"),
])
def test_watchdog_branches(tmp_path, setup, env, expect):
    r = bash(tmp_path, WD + setup + "\ncmd_watchdog", **env)
    assert r.returncode == 0, r.stderr
    assert expect in r.stdout, r.stdout


def test_watchdog_flags_unlistable_close_units(tmp_path):
    body = WD + 'systemctl() { [[ $* != *list-units* ]] || return 1; }\nclosing() { return 0; }\ncmd_watchdog'
    r = bash(tmp_path, body)
    assert "ATTENTION: the close units cannot be listed" in r.stdout


# --- M-5: the supervisor's thresholds ---------------------------------------------------------------------

SUP = GNU + r"""
LABEL=lil-20261230T000000Z; S=$R/windows/$LABEL; mkdir -p "$S"; echo $LABEL > "$LABEL_FILE"; touch "$S/kept" "$S/memory-0.jsonl"
SELF=$R/abort.sh; printf 'echo "$*" >> "%s/calls"\n' "$R" > "$SELF"
n=0
sleep() { n=$((n + 1)); touch "$S/memory-0.jsonl"; (( n < ${ROUNDS:-12} )) || rm -f "$LABEL_FILE"; }
candidate_status() { if (( n < ${DOWN:-0} )); then echo down; else echo ok; fi; }
unit_state() { echo active; }
worker_unit_state() { if (( n < ${RANK_DOWN:-0} )); then echo failed; else echo active; fi; }
lock_free() { return 1; }
"""


@pytest.mark.parametrize(("env", "aborts", "why"), [
    ({}, False, ""),
    ({"RANK_DOWN": "1"}, False, ""),                       # one failed check is not enough
    ({"RANK_DOWN": "2"}, True, "rank or watchdog down"),
    ({"DOWN": "7"}, False, ""),                            # /health may fail 7 times in a row
    ({"DOWN": "8"}, True, "/health failing for 8 checks"),
])
def test_supervisor_thresholds(tmp_path, env, aborts, why):
    r = bash(tmp_path, SUP + "cmd_supervise lil-20261230T000000Z", **env)
    assert r.returncode == 0, r.stderr
    assert any(c.startswith("abort candidate-down") for c in calls(tmp_path)) is aborts
    assert why in r.stderr


def test_supervisor_counts_a_stale_memory_receipt_as_a_rank_failure(tmp_path):
    body = SUP + 'sleep() { n=$((n + 1)); touch -t 202001010000 "$S/memory-0.jsonl"; (( n < 5 )) || rm -f "$LABEL_FILE"; }\n'
    r = bash(tmp_path, body + "touch -t 202001010000 \"$S/memory-0.jsonl\"; cmd_supervise lil-20261230T000000Z")
    assert "rank or watchdog down" in r.stderr and any(c.startswith("abort") for c in calls(tmp_path))


# --- M-5: start's memory gate and watchdog handshake; keep's preconditions --------------------------------

START = FACTS + r"""
LABEL=lil-20261230T000000Z; S=$R/windows/$LABEL; mkdir -p "$S"; echo $LABEL > "$LABEL_FILE"; touch "$S/fenced"; echo "$KIT" > "$S/kit"
core_of() { echo "$R/cores/x/model.safetensors"; }
release_cache() { :; }
touch "$KIT/memwatch.py"
memory_ok() { [[ -z ${LOW:-} ]] && echo "free=110 avail=112"; }
peer_in() { :; }
install() { :; }
unit_state() { echo "${WD_STATE:-active}"; }
"""


def test_start_refuses_when_memory_never_recovers(tmp_path):
    r = bash(tmp_path, START + "cmd_start", LOW="1")
    assert r.returncode == 1 and "memory gate not met within 600 s" in r.stderr
    assert not any("dsv41-lil-r" in c for c in calls(tmp_path))


BASH4 = pytest.mark.skipif(sys.platform == "darwin", reason="cmd_start uses mapfile (bash 4); CI runs bash 5")


@BASH4
def test_start_launches_no_rank_when_the_watchdogs_are_not_healthy(tmp_path):
    r = bash(tmp_path, START + "cmd_start", WD_STATE="failed")
    assert r.returncode == 1 and "memory watchdogs not healthy on both nodes" in r.stderr
    assert not any("--unit dsv41-lil-r" in c for c in calls(tmp_path))


@pytest.mark.parametrize(("setup", "message"), [
    ("", "candidate not started"),
    ('touch "$S/started"', "no passing smoke for this start"),
    ('touch "$S/smoke-ok"; touch -t 203001010000 "$S/started"', "no passing smoke for this start"),
])
def test_keep_needs_a_start_and_a_smoke_newer_than_it(tmp_path, setup, message):
    body = START + setup + "\ncmd_keep"
    r = bash(tmp_path, body)
    assert r.returncode == 1 and message in r.stderr


# --- P0-7: bounded disk and logs -------------------------------------------------------------------------

def test_a_start_is_refused_cleanly_when_a_node_is_short_of_disk(tmp_path):
    r = bash(tmp_path, FACTS + "cmd_fence", DISK_FREE="5", CORES_GB="500")
    assert r.returncode == 1 and "not fencing: disk: only 5G free" in r.stderr
    assert not [p for p in (tmp_path / "windows").iterdir() if p.name.startswith("lil-")]


def test_memwatch_log_stays_bounded_over_a_simulated_week(tmp_path):
    mw = load("memwatch")
    out = tmp_path / "memory-0.jsonl"
    log = mw.RotatingLog(out, max_bytes=64 << 10)
    line = json.dumps({"seq": 0, "time": "2026-12-30T00:00:00+00:00", "avail_gib": 9.5, "breach": None}) + "\n"
    worst = 0
    for seq in range(7 * 86400 // 60):  # a week at one line a minute, each line about 100 bytes
        log.write(line.replace('"seq": 0', f'"seq": {seq}'))
        if seq % 500 == 0:
            worst = max(worst, sum(p.stat().st_size for p in tmp_path.iterdir()))
    assert worst <= 2 * (64 << 10)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["memory-0.jsonl", "memory-0.jsonl.1"]
    old = [json.loads(x)["seq"] for x in (tmp_path / "memory-0.jsonl.1").read_text().splitlines()]
    new = [json.loads(x)["seq"] for x in out.read_text().splitlines()]
    assert old + new == list(range(old[0], new[-1] + 1))  # one monotonic sequence across the rotation


def test_rotation_never_leaves_the_name_missing_and_survives_a_failed_fresh_file(tmp_path, monkeypatch):
    mw = load("memwatch")
    out = tmp_path / "memory-0.jsonl"
    log = mw.RotatingLog(out, max_bytes=100)
    real_replace = mw.os.replace
    seen = []

    def replace(src, dst):  # the moment the name changes hands, the old file must still be there
        seen.append(Path(dst).exists())
        real_replace(src, dst)

    monkeypatch.setattr(mw.os, "replace", replace)
    log.write("a" * 60 + "\n")
    log.write("b" * 60 + "\n")  # past 100 bytes: rotates
    assert seen == [True] and (tmp_path / "memory-0.jsonl.1").read_text() == "a" * 60 + "\n"
    assert out.read_text() == "b" * 60 + "\n" and not (tmp_path / "memory-0.jsonl.new").exists()
    monkeypatch.setattr(mw.os, "link", lambda *a: (_ for _ in ()).throw(OSError("no inodes")))
    log.write("c" * 60 + "\n")  # rotation fails: the current file keeps every line
    assert out.read_text() == "b" * 60 + "\n" + "c" * 60 + "\n"
    assert not (tmp_path / "memory-0.jsonl.new").exists()


def test_a_rotation_that_fails_after_linking_leaves_no_second_name(tmp_path, monkeypatch):
    mw = load("memwatch")
    out = tmp_path / "memory-0.jsonl"
    log = mw.RotatingLog(out, max_bytes=100)
    log.write("a" * 60 + "\n")
    monkeypatch.setattr(mw.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("disk")))
    log.write("b" * 60 + "\n")
    assert not (tmp_path / "memory-0.jsonl.1").exists()  # else the report would count every line twice
    assert out.read_text() == "a" * 60 + "\n" + "b" * 60 + "\n"


@LINUX
def test_worker_log_cap_reaches_the_worker_as_one_quoted_command(tmp_path):
    # ssh joins its command words with spaces and the remote shell parses them again: emulate exactly that.
    state = tmp_path / "windows" / "w"
    state.mkdir(parents=True)
    (state / "rank-1.log").write_bytes(b"x" * (3 << 20))
    body = (GNU + f'STATE={state}; LOG_CAP_MB=2; timeout() {{ shift; "$@"; }}; '
            'ssh() { shift 10; bash -c "$*"; }; cap_logs')
    r = bash(tmp_path, body)
    assert r.returncode == 0, r.stderr
    assert (state / "rank-1.log").stat().st_size == 0 and (state / "rank-1.log.1").stat().st_size == 3 << 20


def test_cap_log_keeps_one_copy_and_empties_the_log_in_place(tmp_path):
    log = tmp_path / "rank-0.log"
    log.write_bytes(b"x" * (3 << 20))
    with log.open("ab") as writer:  # an O_APPEND writer, as systemd's append: opens it
        r = bash(tmp_path, GNU + f'LOG_CAP_MB=2; cap_log "{log}"')
        assert r.returncode == 0, r.stderr
        writer.write(b"after\n")
    assert (tmp_path / "rank-0.log.1").stat().st_size == 3 << 20
    assert log.read_bytes() == b"after\n"  # the writer went on at the new end, with no hole


def test_prune_removes_old_logs_keeps_receipts_and_the_open_window(tmp_path):
    windows = tmp_path / "windows"
    for label in ("lil-20261201T000000Z", "lil-20261229T000000Z", "lil-20261202T000000Z"):
        d = windows / label
        d.mkdir(parents=True)
        (d / "rank-0.log").write_text("big\n")
        (d / "memory-0.jsonl").write_text(json.dumps({"seq": 0, "avail_gib": 9.0, "breach": None}) + "\n")
        (d / "identity.txt").write_text("id\n")
        (d / "bench-1.jsonl").write_text("{}\n")
    (windows / ".memwatch_report.py").write_text((WINDOW / "memwatch_report.py").read_text())
    for label, days in (("lil-20261201T000000Z", 20), ("lil-20261202T000000Z", 20), ("lil-20261229T000000Z", 1)):
        age(windows / label, days * 86400)
    # Like the worker: no windows/current; the head names the open window, never pruned however old.
    r = bash(tmp_path, "PRUNE_DAYS=7 PRUNE_CUR=lil-20261202T000000Z prune_node", DSV41_PY=sys.executable)
    assert r.returncode == 0, r.stderr
    old, fresh, current = (windows / n for n in ("lil-20261201T000000Z", "lil-20261229T000000Z", "lil-20261202T000000Z"))
    assert sorted(p.name for p in old.iterdir()) == ["bench-1.jsonl", "identity.txt", "memory-summary.json", "pruned"]
    assert json.loads((old / "memory-summary.json").read_text())[0]["lowest_gib"] == 9.0
    assert (fresh / "rank-0.log").exists() and (current / "rank-0.log").exists()


def test_prune_rewrites_a_corrupt_summary_and_skips_names_that_are_not_windows(tmp_path):
    windows = tmp_path / "windows"
    d = windows / "lil-20261201T000000Z"
    odd = windows / "lil-20261229T000000Z\nx"  # old, and its first line names a young, valid window
    for folder in (d, odd):
        folder.mkdir(parents=True)
        (folder / "memory-0.jsonl").write_text(json.dumps({"seq": 0, "avail_gib": 9.0, "breach": None}) + "\n")
        (folder / "memory-summary.json").write_text("{trunc")  # cut short by a full disk
        age(folder, 20 * 86400)
    young = windows / "lil-20261229T000000Z"
    young.mkdir()
    (young / "rank-0.log").write_text("live\n")
    (windows / ".memwatch_report.py").write_text((WINDOW / "memwatch_report.py").read_text())
    r = bash(tmp_path, "PRUNE_DAYS=7 prune_node", DSV41_PY=sys.executable)
    assert r.returncode == 0, r.stderr
    assert json.loads((d / "memory-summary.json").read_text())[0]["lowest_gib"] == 9.0
    assert (odd / "memory-0.jsonl").exists() and not (odd / "pruned").exists()
    assert (young / "rank-0.log").exists() and not (young / "pruned").exists()


def test_prune_keeps_the_telemetry_when_its_summary_fails(tmp_path):
    d = tmp_path / "windows" / "lil-20261201T000000Z"
    d.mkdir(parents=True)
    (d / "memory-0.jsonl").write_text("{}\n")
    age(d, 20 * 86400)
    r = bash(tmp_path, "PRUNE_DAYS=7 prune_node", DSV41_PY="/usr/bin/false")
    assert r.returncode != 0 and "no memory summary" in r.stderr
    assert (d / "memory-0.jsonl").exists() and not (d / "pruned").exists()


def test_cmd_prune_names_the_open_window_to_both_nodes(tmp_path):
    body = ('echo lil-20261202T000000Z > "$LABEL_FILE"; touch "$KIT/memwatch_report.py"; peer_in() { cat >/dev/null; }\n'
            'local_fn() { echo "head PRUNE_CUR=$PRUNE_CUR"; }\n'
            'ssh() { grep -m1 PRUNE_CUR; }\ncmd_prune 7')
    r = bash(tmp_path, body)
    assert r.returncode == 0, r.stderr
    assert "head PRUNE_CUR=lil-20261202T000000Z" in r.stdout and "PRUNE_CUR=lil-20261202T000000Z" in r.stdout.splitlines()[-1]


def test_prune_needs_at_least_a_week(tmp_path):
    r = bash(tmp_path, "cmd_prune 3")
    assert r.returncode == 1 and "7 or more" in r.stderr


# --- P1-13b: swap-out, raw MemAvailable, worker would_fire and the report --------------------------------

def test_pswpout_and_worker_would_fire_reach_the_head():
    mw = load("memwatch")
    assert mw.pswpout("pgpgin 1\npswpin 2\npswpout 345\n") == 345 and mw.pswpout("pgpgin 1\n") is None
    follower = mw.WorkerFollower("w", "/x", clock=lambda: 0.0)
    follower.feed('{"seq": 0, "avail_gib": 9, "would_fire": "memavailable-falling-fast", "breach": null}')
    follower.feed('{"seq": 1, "avail_gib": 9, "breach": null}')
    assert follower.take_would_fire() == 1 and follower.take_would_fire() == 0


def test_report_counts_reset_aware_swap_and_reads_the_rotated_file_first(tmp_path):
    report = load("memwatch_report")
    rows = [{"seq": 0, "time": "t0", "avail_gib": 9.5, "memavailable_gib": 9.6, "pswpout": 100, "breach": None},
            {"seq": 1, "time": "t1", "avail_gib": 8.0, "would_fire": "x", "pswpout": 150, "breach": None},
            {"seq": 2, "time": "t2", "avail_gib": 8.5, "worker_would_fire": 2, "warn": "memory-pressure",
             "pswpout": 10, "breach": None},
            {"seq": 3, "time": "t3", "avail_gib": 7.9, "pswpout": 30, "breach": "memavailable-low"}]
    (tmp_path / "memory-0.jsonl.1").write_text("".join(json.dumps(r) + "\n" for r in rows[:2]))
    (tmp_path / "memory-0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[2:]) + "garbage\n")
    [row] = report.report([tmp_path])
    assert (row["lines"], row["would_fire"], row["worker_would_fire"], row["warn"], row["breach"]) == (4, 1, 2, 1, 1)
    assert row["first"] == "t0" and row["last"] == "t3" and row["unreadable"] == 1
    assert row["lowest_gib"] == 7.9 and row["lowest_memavailable_gib"] == 9.6
    assert row["pswpout_delta"] == 50 + 20  # 100 -> 150, a reset, then 10 -> 30


def test_watchdog_argv_bounds_the_memory_log(tmp_path):
    argv = bash(tmp_path, 'STATE=$R/windows/x; LABEL=x; watchdog_argv 0').stdout.splitlines()
    assert argv[argv.index("--max-bytes") + 1] == str(64 << 20)


# --- M-6: binary and config windows ----------------------------------------------------------------------

INSTALL = r"""
install_node() { call install_node; }
peer_fn() { call peer_fn "$@"; }
unit=$HOME/.config/systemd/user/dsv41-watchdog.service
watchdog_unit_kit() { cat "$R/state/unitkit" 2>/dev/null || true; }
systemctl() { case $* in *is-enabled*) cat "$R/state/enabled" 2>/dev/null ;; *show*) cat "$R/state/timer" 2>/dev/null || echo inactive ;; esac; }
prod() { mkdir -p "${unit%/*}"; touch "$unit"; echo "$1" > "$R/state/unitkit"; echo "$2" > "$R/state/enabled"; echo "$3" > "$R/state/timer"; }
"""


@pytest.mark.parametrize(("setup", "refused"), [
    ('prod "$R/kit/other" enabled active', True),
    ('prod "$R/kit/other" enabled inactive', True),    # stopped for the night: still production's tree
    ('prod "$R/kit/other" disabled unknown', True),    # the timer state cannot be read
    ('prod "" enabled active', True),                  # the unit names no kit: unknown refuses
    ('prod "$R/kit/other" disabled inactive', False),  # positively disarmed
    ('prod "$R/kit/other" enabled active; touch "$EXP"', False),  # inside an experiment: P2-0's binary swaps
    ('prod "$KIT" enabled active', False),
    ('', False),                                       # a fresh cluster
])
def test_install_of_another_kit_needs_an_experiment(tmp_path, setup, refused):
    r = bash(tmp_path, INSTALL + setup + "\ncmd_install")
    assert ("install another kit only inside an experiment" in r.stderr) is refused, r.stderr
    if not refused:
        assert "stage tokenizer.json" in r.stderr  # past the guard, stopped by the missing tokenizer


def test_a_start_refuses_a_config_this_kit_did_not_write(tmp_path):
    r = bash(tmp_path, FACTS + "cmd_fence", NODE_CFG="0" * 64)
    assert r.returncode == 1 and "config.toml is not the one this kit installs" in r.stderr


DOWNLOAD = r"""
LABEL=lil-20261230T000000Z; S=$R/windows/$LABEL; mkdir -p "$S"; echo $LABEL > "$LABEL_FILE"; touch "$S/fenced"
"""


@pytest.mark.parametrize(("env", "offline"), [({}, True), ({"DSV41_AUTO": "1"}, True), ({"DSV41_ONLINE": "1"}, False),
                                             ({"DSV41_ONLINE": "1", "DSV41_AUTO": "1"}, True),
                                             ({"DSV41_ONLINE": "0"}, True), ({"DSV41_ONLINE": "false"}, True),
                                             ({"DSV41_ONLINE": "yes"}, True)])
def test_every_start_resolves_offline_unless_a_manual_one_asks_to_download(tmp_path, env, offline):
    r = bash(tmp_path, DOWNLOAD + "cmd_download", **env)
    assert r.returncode == 0, r.stderr
    runs = [c for c in calls(tmp_path) if "--unit dsv41-lil-dl" in c]
    assert len(runs) == 2 and all(("--offline" in c) is offline for c in runs)


def test_store_check_passes_unchanged_and_fails_on_any_difference(tmp_path):
    body = 'store_manifest() { printf "head trust.toml %s\\nhead cores abc\\n" "${TRUST:-t1}"; }\n'
    (tmp_path / "before").write_text("head trust.toml t1\nhead cores abc\n")
    assert bash(tmp_path, body + f'cmd_store check "{tmp_path}/before"').returncode == 0
    r = bash(tmp_path, body + f'cmd_store check "{tmp_path}/before"', TRUST="t2")
    assert r.returncode == 1 and "the shared store changed" in r.stderr and "> head trust.toml t2" in r.stdout


@LINUX
def test_store_manifest_sees_a_new_core_file_and_a_trust_change(tmp_path):
    body = ('mkdir -p "$R/cores/a" "$R/hf"; echo x > "$R/cores/a/m"; echo t > "$R/trust.toml"; '
            'peer_fn() { local_fn "$@"; }; store_manifest > "$R/one"; echo y > "$R/cores/a/n"; store_manifest > "$R/two"; '
            'echo u > "$R/trust.toml"; store_manifest > "$R/three"; mkdir "$R/hf/new"; store_manifest > "$R/four"')
    assert bash(tmp_path, body).returncode == 0
    one, two, three, four = ((tmp_path / n).read_text() for n in ("one", "two", "three", "four"))
    assert len({one, two, three, four}) == 4  # a core file, the trust store and an empty hf/ folder all show
    assert " entries 3\n" in one.splitlines(True)[3] and " entries 4\n" in two.splitlines(True)[3]


@LINUX
def test_store_manifest_hashes_every_publisher_profile_and_sees_one_go(tmp_path):
    body = ('mkdir -p "$R/cores" "$R/hf"; echo a > "$R/lil-publisher.json"; echo b > "$R/warmind-publisher.json"; '
            'peer_fn() { local_fn "$@"; }; store_manifest > "$R/one"; rm "$R/lil-publisher.json"; store_manifest > "$R/two"')
    assert bash(tmp_path, body, PUBLISHER_FILE="warmind-publisher.json").returncode == 0
    one, two = ((tmp_path / n).read_text() for n in ("one", "two"))
    assert "head lil-publisher.json " in one and "head warmind-publisher.json " in one
    assert "lil-publisher.json" not in two and one.count("warmind-publisher.json") == 2  # head and worker


@LINUX
def test_store_manifest_fails_instead_of_printing_a_partial_manifest(tmp_path):
    r = bash(tmp_path, 'mkdir -p "$R/hf"; peer_fn() { local_fn "$@"; }; store_manifest')  # no cores/
    assert r.returncode != 0


@pytest.mark.parametrize(("setup", "message"), [
    ('echo lil-x > "$LABEL_FILE"', "is open; probe only while serving is stopped"),
    ('flare_procs() { echo running; }', "a flare process runs on a node"),
])
def test_probe_refuses_while_anything_serves(tmp_path, setup, message):
    r = bash(tmp_path, "present() { return 1; }; flare_procs() { echo none; }\n" + setup + "\ncmd_probe")
    assert r.returncode == 1 and message in r.stderr
    assert not any("download" in c for c in calls(tmp_path))


def test_probe_compares_the_store_even_when_a_rank_fails(tmp_path):
    body = (r'present() { return 1; }; flare_procs() { echo none; }; sha256sum() { echo "$FLARE_EXE_SHA256  $1"; }'
            '\npeer() { call peer "$@"; [[ $1 != sha256sum ]] || echo "$FLARE_EXE_SHA256  $2"; [[ $2 != download ]]; }'
            '\nhere() { call here "$@"; [[ $2 != download ]] || touch "$R/changed"; }'
            '\nstore_manifest() { [[ -e $R/changed ]] && echo after || echo before; }\ncmd_probe')
    r = bash(tmp_path, body)
    assert r.returncode == 1 and "changed the shared store (and rank 1 did not resolve offline" in r.stderr


def test_probe_fails_when_the_offline_resolve_changes_the_store(tmp_path):
    body = (r'present() { return 1; }; flare_procs() { echo none; }; sha256sum() { echo "$FLARE_EXE_SHA256  $1"; }'
            '\npeer() { call peer "$@"; [[ $1 != sha256sum ]] || echo "$FLARE_EXE_SHA256  $2"; }'
            '\nhere() { call here "$@"; [[ $2 != download ]] || touch "$R/changed"; }'
            '\nstore_manifest() { [[ -e $R/changed ]] && echo after || echo before; }\ncmd_probe')
    r = bash(tmp_path, body)
    assert r.returncode == 1 and "changed the shared store" in r.stderr
    assert any("download" in c and "--offline" in c for c in calls(tmp_path))


# --- M-5: spec_metrics, smoke.py and bench.stream() against a fake server ---------------------------------

def test_spec_metrics_refuses_resets_missing_counters_and_impossible_deltas():
    sm = load("spec_metrics")
    text = ("flare_accepted_draft_tokens_total 10\nflare_verification_draft_tokens_total 40\n"
            "flare_draft_request_rounds_total 5\nflare_verification_request_rounds_total 8\n")
    before = sm.parse_counters(text, "flare")
    after = sm.parse_counters(text.replace(" 10\n", " 30\n").replace(" 40\n", " 80\n").replace(" 5\n", " 15\n")
                              .replace(" 8\n", " 20\n"), "flare")
    delta = sm.counter_delta(before, after, "flare")
    assert delta == {"accepted": 20, "draft_tokens": 40, "drafts": 10, "rounds": 12, "zero_draft_rounds": 2}
    with pytest.raises(ValueError, match="reset"):
        sm.counter_delta(after, before, "flare")
    with pytest.raises(ValueError, match="did not advance"):
        sm.counter_delta(before, before, "flare")
    with pytest.raises(ValueError, match="missing counters"):
        sm.parse_counters("flare_accepted_draft_tokens_total 1\n", "flare")
    bad = dict(after, flare_accepted_draft_tokens_total=200)
    with pytest.raises(ValueError, match="exceed"):
        sm.counter_delta(before, bad, "flare")
    pos = sm.parse_per_position('flare_speculative_drafts_total{depth="1",outcome="offered"} 10\n'
                                'flare_speculative_drafts_total{depth="1",outcome="accepted"} 8\n')
    assert sm.per_position_delta({}, pos)["1"]["accept_rate"] == 0.8
    with pytest.raises(ValueError, match="reset"):
        sm.per_position_delta(pos, {})


@pytest.fixture
def fake_flare():
    """A loopback server that answers like Flare for the routes smoke.py and bench.py use."""
    import http.server
    import threading

    def sse(handler, chunks):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        for chunk in chunks:
            handler.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        handler.wfile.write(b"data: [DONE]\n\n")

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply({"data": [{"id": "m", "max_model_len": 1048576, "owned_by": "flare"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            usage = {"prompt_tokens": 5, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 0}}
            if self.path == "/v1/completions":
                return sse(self, [{"choices": [{"text": "a"}]}, {"choices": [{"text": "b", "finish_reason": "length"}]},
                                  {"choices": [], "usage": usage}])
            if body.get("stream"):
                return sse(self, [{"choices": [{"delta": {"content": "1, 2, 3, "}}]},
                                  {"choices": [{"delta": {"content": "4, 5"}, "finish_reason": "stop"}]},
                                  {"choices": [], "usage": usage}])
            if body.get("tools"):
                call = {"function": {"name": "get_temperature", "arguments": '{"city": "Oslo"}'}}
                return self.reply({"choices": [{"message": {"tool_calls": [call]}}]})
            content = "391" if "17*23" in body["messages"][0]["content"] else "no"
            return self.reply({"choices": [{"message": {"content": content, "reasoning": "think"}}], "usage": usage})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_smoke_passes_against_a_conforming_server(fake_flare, tmp_path):
    smoke = load("smoke")
    results = smoke.run(fake_flare, "m")
    assert [r["name"] for r in results if r["required"] and r["passed"]] == [
        "models", "arithmetic_391", "stream_with_usage", "forced_tool_call"]


def test_smoke_fails_a_wrong_model_name(fake_flare):
    smoke = load("smoke")
    results = {r["name"]: r for r in smoke.run(fake_flare, "other")}
    assert not results["models"]["passed"] and "not listed" in results["models"]["detail"]


def test_bench_stream_measures_ttft_tokens_and_cached_tokens(fake_flare):
    sys.path.insert(0, str(WINDOW))
    try:
        bench = load("bench")
    finally:
        sys.path.remove(str(WINDOW))
    row = bench.stream(fake_flare, "/v1/completions", {"prompt": [1, 2], "stream": True})
    assert row["completion_tokens"] == 3 and row["cached_tokens"] == 0 and row["finish_reason"] == "length"
    assert row["ttft_s"] > 0 and row["decode_tok_s"] > 0
    bench.validate_prefill([row], 5)
    with pytest.raises(ValueError, match="cold-cache"):
        bench.validate_prefill([dict(row, cached_tokens=2)], 5)
