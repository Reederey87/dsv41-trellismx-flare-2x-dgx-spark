"""Mocked-unit rehearsal of the recovery transaction (TODO P0-1), the fence facts check (P1-9b) and the
memory watchdog rules (P1-13). window.sh is sourced (functions only) and systemd, ssh and the other
node are replaced by shell functions that log their calls."""

from __future__ import annotations

import importlib.util
import itertools
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WINDOW = ROOT / "windows" / "lil-gb10"
DATA = Path(__file__).resolve().parent / "data"
GIB = 1 << 30

PRELUDE = r"""
set -euo pipefail
source "$WINDOW_SH"
R="$TMP"; LABEL_FILE=$R/windows/current; KG=$R/production/known-good; EXP=$R/production/experiment
KIT=$R/kit/known; SELF=$KIT/window.sh; BIN=$R/bin/flare; HOME=$R/home
mkdir -p "$R/windows" "$R/production" "$KIT" "$HOME"
printf '    recover) cmd_recover ;;\n' > "$SELF"
call() { printf '%s\n' "$*" >> "$R/calls"; }
flock() { return 0; }
sleep() { :; }
pgrep() { return 1; }
loginctl() { echo yes; }
systemd-run() { call systemd-run "$@"; }
peer() { call peer "$@"; [[ $1 != sha256sum ]] || echo "$CFG  $2"; return "${PEER_RC:-0}"; }
peer_probe() { call peer_probe "$@"; [[ $1 != pgrep ]] || return 1; }
boot_id() { echo "${BOOT:-boot-1}"; }
date() { if [[ $* == *-d* ]]; then echo "2026-12-27 10:00:00 UTC"; else command date "$@"; fi; }
CFG=cfghash
"""


def bash(tmp_path: Path, body: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", PRELUDE + body], check=False, capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "WINDOW_SH": str(WINDOW / "window.sh"),
                               "TMP": str(tmp_path), **env})


def calls(tmp_path: Path) -> list[str]:
    f = tmp_path / "calls"
    return f.read_text().splitlines() if f.exists() else []


# --- P1-9b: every fence checks the node facts, manual serve included ------------------------------

FACTS = r"""
node_facts() {
    printf 'bin=%s\npublisher=%s\nmin_free_kbytes=%s\ndisk_free_gb=500\ncores_gb=0\nconfig=c\nkernel=k\ndriver=d\nstray=0\n' \
        "$FLARE_EXE_SHA256" "$PUBLISHER_JSON_SHA256" "$MIN_FREE_KBYTES"
}
"""


def test_fence_refuses_a_wrong_kernel_reserve_on_one_node(tmp_path):
    r = bash(tmp_path, FACTS + "peer_fn() { node_facts | sed 's/^min_free_kbytes=.*/min_free_kbytes=65536/'; }\n"
                                "cmd_fence")
    assert r.returncode == 1 and "not fencing: vm.min_free_kbytes" in r.stderr
    assert not [p for p in (tmp_path / "windows").iterdir() if p.name.startswith("lil-")]
    assert not any(c.startswith("systemd-run") for c in calls(tmp_path))


def test_fence_passes_the_facts_check_when_both_nodes_agree(tmp_path):
    r = bash(tmp_path, FACTS + "peer_fn() { node_facts; }\ncmd_fence")
    assert "not fencing" not in r.stderr  # it gets past the check (this Mac then lacks a boot id)


# --- P0-1: the recovery units ---------------------------------------------------------------------

def test_recovery_units_survive_a_reboot_and_never_fire_on_enable(tmp_path):
    r = bash(tmp_path, 'recovery_timer "2026-12-27 10:00:00 UTC"; echo ---; recovery_service /x/kit')
    timer, service = r.stdout.split("---\n")
    assert "OnCalendar=2026-12-27 10:00:00 UTC" in timer and "Persistent=true" in timer
    assert "OnUnitInactiveSec=120s" in timer and "Unit=dsv41-recovery.service" in timer
    # OnStartupSec/OnBootSec already lie in the past mid-boot, so enabling would fire them at once.
    assert "OnStartupSec" not in timer and "OnBootSec" not in timer
    assert "ExecStart=/bin/bash /x/kit/window.sh recover" in service
    assert "WantedBy=default.target" in service and "Type=oneshot" in service


def known_good(kit_line: str = "kit=$KIT") -> str:
    return f"printf '%s\\n' \"{kit_line}\" \"config=$CFG\" \"argv=$(common_argv | sha256sum | cut -d' ' -f1)\" \"bin=B\" > \"$KG\"\n"


SYSTEMCTL = r"""
systemctl() {
    call systemctl "$@"
    case "$*" in
        *is-enabled*dsv41-watchdog.timer*) return "${ARMED_RC:-0}" ;;
        *is-enabled*dsv41-recovery*) return 1 ;;
        *show\ dsv41-recovery.timer*) echo active ;;
        *show*) echo inactive ;;
    esac
}
"""


@pytest.mark.parametrize(("setup", "message"), [
    ("", "no known-good record"),
    (known_good("kit=/elsewhere"), "is missing"),
    (known_good() + ': > "$SELF"\n', "has no recover command"),
    (known_good() + 'touch "$EXP"\n', "already open"),
    (known_good(), "production is not armed"),
])
def test_experiment_begin_refuses(tmp_path, setup, message):
    r = bash(tmp_path, SYSTEMCTL + setup + "cmd_experiment_begin", ARMED_RC="1" if "not armed" in message else "0")
    assert r.returncode == 1 and message in r.stderr
    assert not any("disable" in c for c in calls(tmp_path))


def test_experiment_begin_registers_recovery_before_disarming(tmp_path):
    r = bash(tmp_path, SYSTEMCTL + known_good() + "cmd_experiment_begin 30")
    assert r.returncode == 0, r.stderr
    log = calls(tmp_path)
    enable = log.index("systemctl --user enable --now dsv41-recovery.timer")
    assert log.index("systemctl --user enable dsv41-recovery.service") < enable
    assert enable < log.index("systemctl --user disable --now dsv41-watchdog.timer")
    marker = (tmp_path / "production" / "experiment").read_text()
    assert f"known_good={tmp_path}/kit/known" in marker and "deadline=2026-12-27 10:00:00 UTC" in marker
    units = tmp_path / "home" / ".config" / "systemd" / "user"
    assert f"{tmp_path}/kit/known/window.sh recover" in (units / "dsv41-recovery.service").read_text()
    assert bash(tmp_path, SYSTEMCTL + "cmd_experiment_begin 73").returncode == 1


def test_arm_refuses_while_an_experiment_is_open(tmp_path):
    r = bash(tmp_path, 'touch "$EXP"; cmd_arm')
    assert r.returncode == 1 and "an experiment is open" in r.stderr
    r = bash(tmp_path, 'touch "$EXP"; loginctl() { echo no; }; DSV41_RECOVERING=1 cmd_arm')
    assert "an experiment is open" not in r.stderr and "linger" in r.stderr


# --- P0-1: the recovery transaction, fault by fault -----------------------------------------------

RECOVER = SYSTEMCTL + known_good().replace("bin=B", "bin=$FLARE_EXE_SHA256") + r"""
touch "$EXP"
sha256sum() { if [[ ${1:-} == "$R/config.toml" ]]; then echo "${HEAD_CFG:-$CFG}  $1"; else command sha256sum "$@"; fi; }
cmd_restore() { call restore "$@"; return "${RESTORE_RC:-0}"; }
install_node() { call install_node; }
peer_fn() { call peer_fn "$@"; }
wait_check_done() { :; }
candidate_healthy() { return 0; }
recovery_disable() { call recovery_disable; }
present() { if [[ -e $R/serve-running ]]; then rm "$R/serve-running"; return 0; fi; return 1; }
make_window() {  # what a passing serve --auto leaves behind
    local s="$R/windows/lil-20261227T100000Z"
    mkdir -p "$s"; echo lil-20261227T100000Z > "$LABEL_FILE"
    touch "$s/started"; touch -t 203001010000 "$s/smoke-ok"; touch "$s/kept"
    printf 'rank0_exe_sha256=%s\nrank1_exe_sha256=%s\n' "$FLARE_EXE_SHA256" "$FLARE_EXE_SHA256" > "$s/identity.txt"
}
cmd_arm() { call arm "${DSV41_RECOVERING:-}"; if [[ -n ${SERVE_OK:-} ]]; then make_window; touch "$R/serve-running"; fi; }
"""


def recover(tmp_path, **env):
    r = bash(tmp_path, RECOVER + "cmd_recover", **env)
    assert r.returncode == 0, r.stderr  # recovery always exits 0 so its timer retries
    return r


def log_text(tmp_path):
    return (tmp_path / "windows" / "recovery.log").read_text()


def test_recover_happy_path_restores_installs_arms_and_closes(tmp_path):
    recover(tmp_path, SERVE_OK="1")
    log = calls(tmp_path)
    assert log.index("restore watchdog-recovery") < log.index("install_node") < log.index("arm 1")
    assert "recovery_disable" in log and not (tmp_path / "production" / "experiment").exists()
    assert "recovered: known-good" in log_text(tmp_path)
    assert not any(c.startswith("systemd-run") for c in log)  # the armed watchdog's own start served


def test_recover_waits_while_the_worker_is_unreachable(tmp_path):
    recover(tmp_path, PEER_RC="1")
    assert "worker unreachable" in log_text(tmp_path)
    assert not any(c.startswith(("restore", "arm")) for c in calls(tmp_path))
    assert (tmp_path / "production" / "experiment").exists()


def test_recover_retries_an_interrupted_or_incomplete_restore(tmp_path):
    recover(tmp_path, RESTORE_RC="1")
    assert "restore incomplete" in log_text(tmp_path)
    assert not any(c.startswith(("install_node", "arm")) for c in calls(tmp_path))
    recover(tmp_path, SERVE_OK="1")  # the next timer tick, once the restore can complete
    assert not (tmp_path / "production" / "experiment").exists()


def test_recover_refuses_a_config_that_is_not_known_good(tmp_path):
    recover(tmp_path, HEAD_CFG="other")
    assert "does not match the known-good record" in log_text(tmp_path)
    assert not any(c.startswith("arm") for c in calls(tmp_path))


def test_recover_failed_start_launches_its_own_capped_starts(tmp_path):
    recover(tmp_path)  # armed, but the watchdog's start failed and nothing serves
    assert calls(tmp_path).count("restore watchdog-recovery") == 1
    assert (tmp_path / "production" / "recovering").read_text().strip() == "boot-1"
    for _ in range(3):
        recover(tmp_path)  # same boot: no new restore of our own start; one launch per tick
    log = calls(tmp_path)
    assert log.count("restore watchdog-recovery") == 1
    assert sum("serve --auto" in c for c in log) == 3
    assert "3 recovery starts used" in log_text(tmp_path)
    assert (tmp_path / "production" / "experiment").exists()


def test_recover_after_a_reboot_starts_over(tmp_path):
    (tmp_path / "production").mkdir(parents=True)
    (tmp_path / "production" / "recovering").write_text("boot-0\n")
    recover(tmp_path, SERVE_OK="1")
    assert calls(tmp_path)[0:1] and "restore watchdog-recovery" in calls(tmp_path)


def test_recover_only_from_the_known_good_kit_and_only_in_an_experiment(tmp_path):
    r = bash(tmp_path, RECOVER + 'KIT=$R/kit/other; cmd_recover')
    assert r.returncode == 0 and "is not the known-good kit" in log_text(tmp_path)
    assert not any(c.startswith("restore") for c in calls(tmp_path))
    r = bash(tmp_path, RECOVER + 'rm -f "$EXP"; cmd_recover')
    assert r.returncode == 0 and "recovery_disable" in calls(tmp_path)


def test_adopt_needs_a_kept_healthy_candidate(tmp_path):
    r = bash(tmp_path, RECOVER + "cmd_experiment_adopt")
    assert r.returncode == 1 and "no candidate window" in r.stderr
    r = bash(tmp_path, RECOVER + "make_window; cmd_experiment_adopt")
    assert r.returncode == 0, r.stderr
    assert "arm " in calls(tmp_path) and "recovery_disable" in calls(tmp_path)
    assert not (tmp_path / "production" / "experiment").exists()


# --- P1-13: memory watchdog rules -----------------------------------------------------------------

def load_memwatch():
    spec = importlib.util.spec_from_file_location("lil_memwatch_rate", WINDOW / "memwatch.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def trace(name):
    lines = (DATA / name).read_text().splitlines()
    ready = float(lines[0].rsplit("API ready at ", 1)[1].split()[0])
    rows = [tuple(map(float, line.split(","))) for line in lines[1:]]
    return ready, rows


@pytest.mark.parametrize("name", ["memtrace-reboot-gate.csv", "memtrace-window2-bench.csv"])
def test_rate_rule_never_fires_on_recorded_production_traces(name):
    mw = load_memwatch()
    ready, rows = trace(name)
    rule = mw.RateRule(floor_gib=5, horizon_s=2)
    fired = [t for t, avail in rows if rule.observe(t, avail * GIB, armed=t >= ready)]
    assert fired == []
    assert min(a for t, a in rows if t >= ready) > 8  # the traces include the bench load


def test_rate_rule_ignores_the_startup_ramp_until_armed():
    mw = load_memwatch()
    ready, rows = trace("memtrace-reboot-gate.csv")
    ramp = [(t, a) for t, a in rows if t < ready]
    assert ramp[0][1] - ramp[-1][1] > 90  # about 100 GiB loaded before /health
    rule = mw.RateRule(5, 2)
    assert not any(rule.observe(t, a * GIB, armed=False) for t, a in ramp)


def test_rate_rule_fires_on_a_fast_drop_after_health():
    mw = load_memwatch()
    rule = mw.RateRule(5, 2)
    samples = [(0.0, 9.0), (0.5, 9.0), (1.0, 7.5), (1.5, 6.0)]  # 3 GiB/s from 9 GiB
    hits = [rule.observe(t, a * GIB, armed=True) for t, a in samples]
    assert hits == [False, False, False, True]  # two consecutive projected crossings
    slow = mw.RateRule(5, 2)
    assert not any(slow.observe(t * 0.5, (9 - 0.1 * t) * GIB, True) for t in range(20))  # 0.2 GiB/s, 9 to 7 GiB


def test_available_subtracts_driver_memory_booked_as_reclaimable():
    mw = load_memwatch()
    base = {"MemAvailable": 100 * GIB, "KReclaimable": 1 * GIB, "SReclaimable": 1 * GIB}
    assert mw.available(base) == 100 * GIB
    assert mw.available({**base, "KReclaimable": 91 * GIB}) == 10 * GIB
    assert mw.available({"MemAvailable": 7 * GIB}) == 7 * GIB  # older kernels: fields absent


def test_psi_parse_and_meminfo_optional_fields():
    mw = load_memwatch()
    text = "some avg10=1.50 avg60=0.00 avg300=0.00 total=10\nfull avg10=12.00 avg60=0.00 avg300=0.00 total=9\n"
    assert mw.psi(text) == {"some": 1.5, "full": 12.0}
    kb = 1024 * 1024
    info = (f"MemTotal: {121 * kb} kB\nMemFree: {9 * kb} kB\nMemAvailable: {9 * kb} kB\nSwapTotal: 0 kB\n"
            f"SwapFree: 0 kB\nKReclaimable: {kb} kB\nSReclaimable: {kb} kB\n")
    assert mw.parse(info)["KReclaimable"] == GIB


def test_watchdog_argv_passes_the_rate_rule_settings(tmp_path):
    r = bash(tmp_path, 'STATE=$R/windows/x; LABEL=x; watchdog_argv 1')
    argv = r.stdout.splitlines()
    pairs = dict(itertools.pairwise(argv))
    assert pairs["--arm-file"] == f"{tmp_path}/windows/x/rate-armed"
    assert pairs["--rate-mode"] in {"shadow", "enforce"} and pairs["--rate-floor-gib"] == "5"
    assert "--worker" not in argv


@pytest.mark.parametrize("mode", ["shadow", "enforce"])
def test_memwatch_loop_shadow_logs_and_enforce_kills(tmp_path, monkeypatch, mode):
    mw = load_memwatch()
    kb = 1024 * 1024
    levels = [9.0, 9.0, 7.5, 6.0, 6.0, 6.0, 3.0]  # GiB; a 3 GiB/s fall, then under the 5 GiB kill floor
    feed = iter(levels)
    clock = [0.0]

    class FakePath(type(Path())):
        def read_text(self, *a, **k):
            if str(self) == "/proc/meminfo":
                g = next(feed)
                return (f"MemTotal: {121 * kb} kB\nMemFree: {int(g * kb)} kB\nMemAvailable: {int(g * kb)} kB\n"
                        f"SwapTotal: 0 kB\nSwapFree: 0 kB\n")
            if str(self) == "/proc/pressure/memory":
                return "some avg10=0.00 avg60=0 avg300=0 total=0\nfull avg10=0.00 avg60=0 avg300=0 total=0\n"
            return super().read_text(*a, **k)

    killed = []
    monkeypatch.setattr(mw, "Path", FakePath)
    monkeypatch.setattr(mw, "kill_rank", lambda unit: killed.append(unit) or True)
    monkeypatch.setattr(mw.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(mw.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    arm = tmp_path / "rate-armed"
    arm.touch()
    out = tmp_path / "memory.jsonl"
    monkeypatch.setattr(sys, "argv", ["memwatch", "--rank-unit", "r0", "--out", str(out), "--kill-gib", "5",
                                      "--abort-gib", "4", "--samples", "2", "--arm-file", str(arm),
                                      "--rate-mode", mode])
    assert mw.main() == 2 and killed == ["r0"]
    import json
    records = [json.loads(line) for line in out.read_text().splitlines()]
    if mode == "enforce":
        assert records[-1]["breach"] == "memavailable-falling-fast" and records[-1]["seq"] == 3
    else:
        assert any(r.get("would_fire") for r in records)
        assert records[-1]["breach"] == "memavailable-below-kill"
    # one routine line per second at 0.5 s sampling, plus every sample that trips or warns
    assert [r["seq"] for r in records if not r.get("would_fire") and not r["breach"]] == ([0, 2] if mode == "enforce" else [0, 2, 4])
    assert records[0]["psi_full10"] == 0.0


@pytest.mark.parametrize(("reason", "open_", "starts"), [
    ("abort-step-wait-ready-failed", True, True), ("abort-memwatch-worker-telemetry-lost", True, True),
    ("abort-candidate-down", True, True), ("abort-deadline", True, True), ("watchdog-stale-after-reboot", True, True),
    ("manual", True, False), ("experiment-begin", True, False), ("watchdog-recovery", True, False),
    ("abort-step-start-failed", False, False),
])
def test_a_failed_candidate_starts_recovery_at_once(tmp_path, reason, open_, starts):
    r = bash(tmp_path, ('touch "$EXP"; ' if open_ else "") + f"systemctl() {{ call systemctl \"$@\"; }}; "
                                                              f"experiment_failed {reason}")
    assert r.returncode == 0
    assert ("systemctl --user start --no-block dsv41-recovery.service" in calls(tmp_path)) is starts
