"""Mocked-unit rehearsal of the recovery transaction (TODO P0-1), the fence facts check (P1-9b) and the
memory watchdog rules (P1-13). window.sh is sourced (functions only); systemd, ssh, the other node and
the slow steps are replaced by shell functions that keep their state in files and log their calls."""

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
R="$TMP"; LABEL_FILE=$R/windows/current; KG=$R/production/known-good; EXP=$R/production/experiment; ATTN=$R/production/attention
KIT=$R/kit/known; SELF=$KIT/window.sh; BIN=$R/bin/flare; HOME=$R/home
mkdir -p "$R/windows" "$R/production" "$R/state" "$KIT" "$HOME"
: > "$SELF"; echo RECOVERY_FORMAT=1 > "$KIT/window.conf"
call() { printf '%s\n' "$*" >> "$R/calls"; }
flock() { return "${FLOCK_RC:-0}"; }
sleep() { :; }
pgrep() { return 1; }
loginctl() { echo yes; }
systemd-run() { call systemd-run "$@"; }
peer() {
    call peer "$@"
    case $1 in
        sha256sum) if [[ $2 == "$BIN" ]]; then echo "$FLARE_EXE_SHA256  $2"; else echo "$CFG  $2"; fi ;;
        loginctl) echo yes ;;
    esac
    return "${PEER_RC:-0}"
}
peer_probe() { call peer_probe "$@"; [[ $1 != pgrep ]] || return 1; }
date() { if [[ $* == *-d* ]]; then echo "2026-12-27 10:00:00 UTC"; else command date "$@"; fi; }
INHIBIT=$R/state/inhibit
ss() { cat "$R/state/listening" 2>/dev/null || true; }  # the client gate port: listening while the file has a line
CFG=$(config_text | command sha256sum | cut -d' ' -f1)  # the config install writes
"""


def bash(tmp_path: Path, body: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", PRELUDE + body], check=False, capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "WINDOW_SH": str(WINDOW / "window.sh"),
                               "TMP": str(tmp_path), **env})


def calls(tmp_path: Path) -> list[str]:
    f = tmp_path / "calls"
    return f.read_text().splitlines() if f.exists() else []


def exists(tmp_path: Path, rel: str) -> bool:
    return (tmp_path / rel).exists()


# --- P1-9b: every fence checks the node facts, manual serve included ------------------------------

FACTS = r"""
node_facts() {
    printf 'bin=%s\npublisher=%s\nmin_free_kbytes=%s\ndisk_free_gb=%s\ncores_gb=%s\nconfig=%s\nkernel=k\ndriver=d\nstray=0\n' \
        "$FLARE_EXE_SHA256" "$PUBLISHER_JSON_SHA256" "$MIN_FREE_KBYTES" "${DISK_FREE:-500}" "${CORES_GB:-0}" "${NODE_CFG:-$CFG}"
}
peer_fn() { node_facts; }
cp() { if [[ $1 == /proc/* ]]; then echo boot-1 > "$2"; else command cp "$@"; fi; }
systemctl() { call systemctl "$@"; [[ $* != *show* ]] || echo inactive; }
armed_kit() { cat "$R/state/armed" 2>/dev/null; }
"""


def test_fence_refuses_a_wrong_kernel_reserve_on_one_node(tmp_path):
    r = bash(tmp_path, FACTS + "peer_fn() { node_facts | sed 's/^min_free_kbytes=.*/min_free_kbytes=65536/'; }\n"
                                "cmd_fence")
    assert r.returncode == 1 and "not fencing: vm.min_free_kbytes" in r.stderr  # a failure, not a refusal (3)
    assert not [p for p in (tmp_path / "windows").iterdir() if p.name.startswith("lil-")]
    assert not any(c.startswith("systemd-run") for c in calls(tmp_path))


def test_fence_opens_a_window_that_records_its_kit_when_both_nodes_agree(tmp_path):
    r = bash(tmp_path, FACTS + "cmd_fence")
    assert r.returncode == 0, r.stderr
    label = (tmp_path / "windows" / "current").read_text().strip()
    state = tmp_path / "windows" / label
    assert (state / "kit").read_text().strip() == f"{tmp_path}/kit/known" and (state / "fenced").exists()
    assert any(c.startswith("systemd-run --user --collect --unit dsv41-lil-deadline") for c in calls(tmp_path))


@pytest.mark.parametrize(("setup", "message"), [
    ("echo lil-x > \"$LABEL_FILE\"; ", "is still open"),
    ("touch \"$R/production/recovering\"; ", "recovery of the known-good arm is in progress"),
    ("", "another controller command holds the lock"),
    ("DSV41_AUTO=1; ", "not armed with this kit"),  # disarmed
    ("DSV41_AUTO=1; echo \"$R/kit/other\" > \"$R/state/armed\"; ", "not armed with this kit"),
    # an adoption that died after enabling its watchdog: armed with this kit, but not the known-good one
    ("DSV41_AUTO=1; echo \"$KIT\" > \"$R/state/armed\"; touch \"$EXP\"; echo kit=/elsewhere > \"$KG\"; ",
     "not the known-good kit"),
])
def test_fence_refusals_exit_3_and_touch_nothing(tmp_path, setup, message):
    env = {"FLOCK_RC": "1"} if "lock" in message else {}
    r = bash(tmp_path, FACTS + setup + "cmd_fence", **env)
    assert r.returncode == 3 and message in r.stderr
    assert not any(c.startswith(("systemd-run", "peer")) for c in calls(tmp_path))
    assert not [p for p in (tmp_path / "windows").iterdir() if p.name.startswith("lil-")]


def test_an_automatic_start_of_the_armed_kit_is_not_refused_by_a_recovery_in_progress(tmp_path):
    r = bash(tmp_path, FACTS + 'touch "$R/production/recovering"; echo "$KIT" > "$R/state/armed"; DSV41_AUTO=1; cmd_fence')
    assert r.returncode == 0, r.stderr
    label = (tmp_path / "windows" / "current").read_text().strip()
    assert (tmp_path / "windows" / label / "auto").exists()


@pytest.mark.parametrize(("kit", "auto", "message"), [
    ("$R/kit/other", "", "opened by another kit"),
    ("$KIT", "1", "is an automatic start"),
])
def test_serve_continues_only_a_manual_window_of_its_own_kit(tmp_path, kit, auto, message):
    s = "$R/windows/lil-20261227T100000Z"
    setup = (f'mkdir -p "{s}"; echo lil-20261227T100000Z > "$LABEL_FILE"; echo "{kit}" > "{s}/kit"; '
             f'touch "{s}/fenced"; [[ -z "{auto}" ]] || touch "{s}/auto"; ')
    r = bash(tmp_path, setup + "cmd_serve")
    assert r.returncode == 1 and message in r.stderr


@pytest.mark.parametrize(("fence_rc", "recovers"), [(1, True), (3, False)])
def test_a_failed_fence_starts_recovery_but_a_refusal_does_not(tmp_path, fence_rc, recovers):
    r = bash(tmp_path, f'touch "$EXP"; cmd_fence() {{ exit {fence_rc}; }}; '
                       'experiment_failed() { call experiment_failed "$@"; }; cmd_serve')
    assert r.returncode == 1
    assert ("experiment_failed abort-fence-failed" in calls(tmp_path)) is recovers


# --- P0-1: the recovery units ---------------------------------------------------------------------

def test_recovery_units_fire_only_at_the_deadline_or_boot_and_retry_themselves(tmp_path):
    r = bash(tmp_path, 'recovery_timer "2026-12-27 10:00:00 UTC"; echo ---; recovery_service /x/kit')
    timer, service = r.stdout.split("---\n")
    assert "OnCalendar=2026-12-27 10:00:00 UTC" in timer and "Persistent=true" in timer
    # A monotonic trigger would fire at enable: OnStartupSec/OnBootSec lie in the past mid-boot, and
    # OnUnitInactiveSec counts from the service's last run, even one from an earlier experiment.
    for key in ("OnStartupSec", "OnBootSec", "OnUnitInactiveSec", "OnUnitActiveSec", "OnActiveSec"):
        assert key not in timer
    assert "ExecStart=/bin/bash /x/kit/window.sh recover" in service and "Type=oneshot" in service
    assert "Restart=on-failure" in service and "RestartSec=120s" in service
    assert "StartLimitIntervalSec=0" in service and "WantedBy=default.target" in service


def test_armed_kit_needs_the_watchdog_timer_enabled_and_running(tmp_path):
    body = ('mkdir -p "$HOME/.config/systemd/user"; '
            'echo "ExecStart=/bin/bash $R/kit/k1/window.sh watchdog" > "$HOME/.config/systemd/user/dsv41-watchdog.service"; '
            'systemctl() { [[ $* != *is-enabled* ]] || return "${ENABLED_RC:-0}"; echo "${TIMER:-active}"; }; armed_kit')
    assert bash(tmp_path, body).stdout.strip() == f"{tmp_path}/kit/k1"
    assert bash(tmp_path, body, ENABLED_RC="1").returncode != 0
    assert bash(tmp_path, body, TIMER="inactive").returncode != 0  # enabled but stopped is not armed


# --- P0-1: experiment begin -----------------------------------------------------------------------

SYSTEMCTL = r"""
systemctl() {
    call systemctl "$@"
    case "$*" in
        *show\ dsv41-recovery.timer*) echo active ;;
        *show*) echo inactive ;;
    esac
}
armed_kit() { cat "$R/state/armed" 2>/dev/null; }
"""


def known_good(kit: str = "$KIT") -> str:
    return (f"printf '%s\\n' \"kit={kit}\" \"config=$CFG\" \"argv=$(common_argv | sha256sum | cut -d' ' -f1)\" "
            "\"bin=$FLARE_EXE_SHA256\" > \"$KG\"\n")


ARMED = 'echo "$KIT" > "$R/state/armed"\n'


@pytest.mark.parametrize(("setup", "arg", "message"), [
    ("", "", "no known-good record"),
    (known_good("/elsewhere"), "", "is missing"),
    (known_good() + ARMED + ': > "$KIT/window.conf"\n', "", "has no recovery support"),
    (known_good() + ARMED + 'touch "$EXP"\n', "", "already open"),
    (known_good(), "", "not armed with the known-good kit"),
    (known_good() + 'echo "$R/kit/other" > "$R/state/armed"\n', "", "not armed with the known-good kit"),
    (known_good() + ARMED, "5m", "must be 10m to 72h"),
    (known_good() + ARMED, "73h", "must be 10m to 72h"),
    (known_good() + ARMED, "6", "takes a duration"),
])
def test_experiment_begin_refuses(tmp_path, setup, arg, message):
    r = bash(tmp_path, SYSTEMCTL + setup + f"cmd_experiment_begin {arg}")
    assert r.returncode == 1 and message in r.stderr
    assert not any("enable" in c for c in calls(tmp_path))


def test_experiment_begin_registers_recovery_before_disarming(tmp_path):
    r = bash(tmp_path, SYSTEMCTL + known_good() + ARMED + "cmd_experiment_begin 08h")  # base 10, not octal
    assert r.returncode == 0, r.stderr
    log = calls(tmp_path)
    reset = log.index("systemctl --user reset-failed dsv41-recovery.timer dsv41-recovery.service")
    enable = log.index("systemctl --user enable --now dsv41-recovery.timer")
    assert reset < log.index("systemctl --user enable dsv41-recovery.service") < enable
    assert enable < log.index("systemctl --user disable --now dsv41-watchdog.timer")
    marker = (tmp_path / "production" / "experiment").read_text()
    assert f"known_good={tmp_path}/kit/known" in marker and "deadline=2026-12-27 10:00:00 UTC" in marker
    units = tmp_path / "home" / ".config" / "systemd" / "user"
    assert f"{tmp_path}/kit/known/window.sh recover" in (units / "dsv41-recovery.service").read_text()


def test_begin_waits_for_the_production_lock(tmp_path):
    r = bash(tmp_path, SYSTEMCTL + known_good() + ARMED + "cmd_experiment_begin", FLOCK_RC="1")
    assert r.returncode == 1 and "production lock" in r.stderr and not calls(tmp_path)


# --- P0-1: arm ------------------------------------------------------------------------------------

ARM = r"""
peer() { call peer "$@"; [[ $1 != loginctl ]] || echo yes; }
local_fn() { call local_fn "$@"; return "${INSTALL_RC:-0}"; }
peer_fn() { call peer_fn "$@"; }
record_known_good() { call record "$1"; echo "kit=$KIT" > "$1"; }
wait_check_done() { :; }
systemctl() {
    call systemctl "$@"
    case "$*" in
        *enable\ --now\ dsv41-watchdog.timer*) [[ ! -e $R/production/known-good ]] && touch "$R/state/kg-absent-at-enable"; return "${ENABLE_RC:-0}" ;;
        *show\ dsv41-watchdog.timer*) [[ $(grep -c 'enable --now' "$R/calls") -gt 0 ]] && echo active || echo inactive ;;
        *show*) echo inactive ;;
    esac
}
"""


def test_arm_refuses_while_an_experiment_is_open(tmp_path):
    r = bash(tmp_path, ARM + 'KIT=$R/kit/known; touch "$EXP"; cmd_arm')
    assert r.returncode == 1 and "an experiment is open" in r.stderr
    r = bash(tmp_path, ARM + 'touch "$EXP"; loginctl() { echo no; }; DSV41_RECOVERING=1 cmd_arm')
    assert "an experiment is open" not in r.stderr and "linger" in r.stderr


def test_arm_installs_and_prepares_the_record_before_enabling_and_publishes_it_after(tmp_path):
    r = bash(tmp_path, ARM + 'echo kit=old > "$KG"; cmd_arm')
    assert r.returncode == 0, r.stderr
    log = calls(tmp_path)
    assert log.index("local_fn install_node") < log.index(f"record {tmp_path}/production/known-good.next")
    assert log.index(f"record {tmp_path}/production/known-good.next") < log.index(
        "systemctl --user enable --now dsv41-watchdog.timer")
    assert exists(tmp_path, "state/kg-absent-at-enable")  # the old record is retired first
    assert (tmp_path / "production" / "known-good").read_text().strip() == f"kit={tmp_path}/kit/known"


@pytest.mark.parametrize("env", [{"INSTALL_RC": "1"}, {"ENABLE_RC": "1"}])
def test_a_failed_arm_leaves_no_stale_known_good_record(tmp_path, env):
    r = bash(tmp_path, ARM + 'echo kit=old > "$KG"; cmd_arm', **env)
    assert r.returncode == 1
    record = tmp_path / "production" / "known-good"
    if "INSTALL_RC" in env:
        assert record.read_text().strip() == "kit=old"  # nothing changed yet: the old arm still serves
    else:
        assert not record.exists()  # the arm changed but was not confirmed: experiments refuse to begin


# --- P0-1: the recovery transaction, fault by fault -----------------------------------------------

RECOVER = SYSTEMCTL + 'if [[ ! -e $R/state/init ]]; then  # first run only: state carries over between runs\n' + \
    known_good() + ARMED + 'touch "$EXP" "$R/state/init"\nfi\n' + r"""
sha256sum() {
    case ${1:-} in
        "$R/config.toml") echo "${HEAD_CFG:-$CFG}  $1" ;;
        "$BIN") echo "$FLARE_EXE_SHA256  $1" ;;
        *) command sha256sum "$@" ;;
    esac
}
wait_check_done() { :; }
window_boot() { cat "$STATE/boot" 2>/dev/null || echo this; }
closing() { return 1; }
local_fn() { call local_fn "$@"; return "${INSTALL_RC:-0}"; }
peer_fn() { call peer_fn "$@"; }
start_facts() { echo "${FACTS_WHY:-}"; }
candidate_healthy() { return 0; }
recovery_disable() { call recovery_disable; [[ -e $R/production/experiment ]] && touch "$R/state/disabled-before-close"; return "${DISABLE_RC:-0}"; }
present() {
    case $1 in
        dsv41-lil-serve.service) [[ -e $R/state/serve ]] && { rm "$R/state/serve"; return 0; }; return 1 ;;
        dsv41-recovery.service) [[ -e $R/state/recovery-running ]] ;;
        *) return 1 ;;
    esac
}
make_window() {  # KIT AUTO: what a start of that kit leaves behind once kept
    local s="$R/windows/lil-20261227T100000Z"
    rm -rf "$s"; mkdir -p "$s"; echo lil-20261227T100000Z > "$LABEL_FILE"; echo "$1" > "$s/kit"
    if [[ -n $2 ]]; then touch "$s/auto"; fi
    touch "$s/started"; touch -t 203001010000 "$s/smoke-ok"; touch "$s/kept"
    printf 'rank0_exe_sha256=%s\nrank1_exe_sha256=%s\n' "$FLARE_EXE_SHA256" "$FLARE_EXE_SHA256" > "$s/identity.txt"
}
serve_starts() { if [[ -n ${SERVE_OK:-} ]]; then make_window "${SERVE_KIT:-$KIT}" auto; touch "$R/state/serve"; fi; }
cmd_restore() { call restore "$@"; [[ ${RESTORE_RC:-0} == 0 ]] || return 1; rm -f "$LABEL_FILE"; }
if [[ -z ${REAL_ARM:-} ]]; then cmd_arm() { call arm "${DSV41_RECOVERING:-}${DSV41_ADOPT:-}"; echo "$KIT" > "$R/state/armed"; }; fi
systemctl() {  # the production timer is armed while state/armed exists
    call systemctl "$@"
    local u="$HOME/.config/systemd/user/dsv41-watchdog.service"
    case "$*" in
        *start\ dsv41-watchdog.service*) [[ -z ${WATCHDOG_SERVES:-} ]] || serve_starts ;;
        *stop\ dsv41-watchdog.timer*|*disable\ --now\ dsv41-watchdog.timer*) rm -f "$R/state/armed" ;;
        *enable\ --now\ dsv41-watchdog.timer*)
            [[ ${ENABLE_RC:-0} == 0 ]] || return 1
            sed -n 's|^ExecStart=/bin/bash \(.*\)/window\.sh watchdog$|\1|p' "$u" 2>/dev/null > "$R/state/armed"
            [[ -s $R/state/armed ]] || rm -f "$R/state/armed" ;;
        *is-enabled\ --quiet\ dsv41-watchdog.timer*) [[ -e $R/state/armed ]] ;;
        *show\ dsv41-watchdog.timer*) if [[ -e $R/state/armed ]]; then echo active; else echo inactive; fi ;;
        *show\ dsv41-recovery.timer*) echo active ;;
        *show*) echo inactive ;;
    esac
}
systemd-run() { call systemd-run "$@"; [[ $* != *serve\ --auto* ]] || serve_starts; }
"""


def recover(tmp_path, setup="", expect=None, **env):
    r = bash(tmp_path, RECOVER + setup + "cmd_recover", **env)
    if expect is not None:
        assert r.returncode == expect, r.stderr
    return r


def log_text(tmp_path):
    f = tmp_path / "windows" / "recovery.log"
    return f.read_text() if f.exists() else ""


CANDIDATE = 'make_window "$R/kit/candidate" ""\n'


def test_recover_stops_the_candidate_installs_and_the_armed_watchdog_serves(tmp_path):
    recover(tmp_path, CANDIDATE + 'rm "$R/state/armed"\n', expect=0, SERVE_OK="1", WATCHDOG_SERVES="1")
    log = calls(tmp_path)
    restore = log.index("restore watchdog-recovery lil-20261227T100000Z")
    assert restore < log.index("local_fn install_node") < log.index("arm 1")
    assert log.index("arm 1") < log.index("systemctl --user start dsv41-watchdog.service")
    assert not any("serve --auto" in c for c in log)  # the watchdog's own start served
    assert "recovery_disable" in log and not exists(tmp_path, "state/disabled-before-close")
    assert not exists(tmp_path, "production/experiment") and not exists(tmp_path, "production/recovering")
    assert "recovered: known-good" in log_text(tmp_path)


def test_recover_waits_while_the_worker_is_unreachable(tmp_path):
    recover(tmp_path, CANDIDATE, expect=1, PEER_RC="1")
    assert "ATTENTION: worker unreachable" in log_text(tmp_path)
    assert not any(c.startswith(("restore", "arm", "local_fn")) for c in calls(tmp_path))


def test_recover_retries_while_the_production_lock_is_busy(tmp_path):
    recover(tmp_path, CANDIDATE, expect=1, FLOCK_RC="1")
    assert "lock is busy" in log_text(tmp_path) and not calls(tmp_path)


def test_recover_retries_an_interrupted_or_incomplete_restore(tmp_path):
    recover(tmp_path, CANDIDATE, expect=1, RESTORE_RC="1")
    assert "incomplete" in log_text(tmp_path)
    assert not any(c.startswith(("local_fn", "arm")) for c in calls(tmp_path))
    recover(tmp_path, expect=0, SERVE_OK="1", WATCHDOG_SERVES="1")  # the next run, once the restore completes
    assert not exists(tmp_path, "production/experiment")


@pytest.mark.parametrize(("env", "message"), [({"HEAD_CFG": "other"}, "does not match the known-good record"),
                                              ({"INSTALL_RC": "1"}, "known-good install failed")])
def test_recover_refuses_to_arm_on_a_bad_install(tmp_path, env, message):
    recover(tmp_path, 'rm "$R/state/armed"\n', expect=1, **env)
    assert message in log_text(tmp_path) and not any(c.startswith("arm") for c in calls(tmp_path))


def test_recover_starts_itself_when_the_watchdog_budget_is_spent(tmp_path):
    recover(tmp_path, expect=0, SERVE_OK="1")  # the watchdog check starts nothing (budget spent)
    assert sum("serve --auto" in c for c in calls(tmp_path)) == 1
    assert (tmp_path / "production" / "recovery-attempts").read_text().count("\n") == 1
    assert not exists(tmp_path, "production/experiment")


def test_recover_spends_no_attempt_while_the_node_facts_fail(tmp_path):
    recover(tmp_path, expect=1, FACTS_WHY="vm.min_free_kbytes differs")
    assert "not starting: vm.min_free_kbytes" in log_text(tmp_path)
    assert not any("serve --auto" in c for c in calls(tmp_path)) and not exists(tmp_path, "production/recovery-attempts")


def test_recover_caps_its_own_starts_then_waits_for_a_person(tmp_path):
    for _ in range(3):
        recover(tmp_path, expect=1)  # each start fails to serve
    recover(tmp_path, expect=0)  # cap reached: stop retrying, leave the experiment open for a person
    assert sum("serve --auto" in c for c in calls(tmp_path)) == 3
    assert "3 recovery starts used" in log_text(tmp_path) and exists(tmp_path, "production/experiment")


def test_recover_fails_closed_on_an_unreadable_start_record(tmp_path):
    recover(tmp_path, 'mkdir "$R/production/recovery-attempts"\n', expect=0)
    assert "unreadable" in log_text(tmp_path) or "cannot record" in log_text(tmp_path)
    assert not any("serve --auto" in c for c in calls(tmp_path))


def test_recover_accepts_a_known_good_start_after_a_reboot_without_tearing_it_down(tmp_path):
    recover(tmp_path, 'make_window "$KIT" auto; ingress_sync() { call ingress_sync; }\n', expect=0)
    log = calls(tmp_path)
    assert not any(c.startswith(("restore", "local_fn", "arm", "systemd-run")) for c in log)
    assert not exists(tmp_path, "production/experiment")
    assert log[-1] == "ingress_sync"  # the closed experiment brings the client gate in line last


def test_recover_after_a_reboot_opens_the_client_gate_for_the_kept_known_good_start(tmp_path):
    gate = r"""
eval "base_$(declare -f systemctl)"
systemctl() {
    case "$*" in
        *show\ dsv41-lil-r0.service*) echo active ;;
        *show\ dsv41-ingress.socket*) call systemctl "$@"; if [[ -e $R/state/gate ]]; then echo active; else echo inactive; fi ;;
        *) base_systemctl "$@" ;;
    esac
}
systemd-run() { call systemd-run "$@"; [[ $* != *dsv41-ingress* ]] || { touch "$R/state/gate"; echo l > "$R/state/listening"; }; }
curl() { [[ $* == *:8012/health* && -e $R/state/gate ]] && echo '{"status":"ok"}'; }
make_window "$KIT" auto
"""
    recover(tmp_path, gate, expect=0)
    runs = [c for c in calls(tmp_path) if c.startswith("systemd-run")]
    assert len(runs) == 1 and "--unit dsv41-ingress" in runs[0]
    assert exists(tmp_path, "state/gate") and not exists(tmp_path, "production/experiment")


def test_recover_repairs_a_lost_arm_without_touching_what_serves(tmp_path):
    before = 'make_window "$KIT" auto; rm "$R/state/armed"; cp "$KG" "$R/state/kg-before"\n'
    recover(tmp_path, before, expect=0, REAL_ARM="1")  # the real arm: units only, no install, record kept
    log = calls(tmp_path)
    assert "systemctl --user enable --now dsv41-watchdog.timer" in log
    assert not any(c.startswith(("restore", "local_fn", "peer_fn")) for c in log)
    assert (tmp_path / "state" / "armed").read_text().strip() == f"{tmp_path}/kit/known"
    assert (tmp_path / "production" / "known-good").read_text() == (tmp_path / "state" / "kg-before").read_text()


def test_recover_installs_once_when_nothing_serves_then_arms_with_units_only(tmp_path):
    recover(tmp_path, 'rm "$R/state/armed"\n', expect=0, REAL_ARM="1", SERVE_OK="1", WATCHDOG_SERVES="1")
    assert calls(tmp_path).count("local_fn install_node") == 1


def test_recover_takes_the_window_lock_after_marking_recovery(tmp_path):
    recover(tmp_path, 'lock_wait() { [[ -e $R/production/recovering ]] && call barrier-after-marker; }\n'
                      'make_window "$KIT" auto\n', expect=0)
    assert "barrier-after-marker" in calls(tmp_path)


def test_recover_restores_a_known_good_start_left_from_an_earlier_boot(tmp_path):
    recover(tmp_path, 'make_window "$KIT" auto; echo earlier > "$R/windows/lil-20261227T100000Z/boot"\n',
            expect=0, SERVE_OK="1", WATCHDOG_SERVES="1")
    assert "restore watchdog-recovery lil-20261227T100000Z" in calls(tmp_path)


def test_recover_stops_retrying_a_window_whose_close_retries_are_spent(tmp_path):
    s = "$R/windows/lil-20261227T100000Z"
    recover(tmp_path, f'{CANDIDATE}touch "{s}/restore-incomplete"; printf "1\\n2\\n3\\n" > "{s}/close-retries"\n',
            expect=0)
    assert "a person must look" in log_text(tmp_path) and not any(c.startswith("restore") for c in calls(tmp_path))
    assert exists(tmp_path, "production/experiment")


def test_recover_retries_when_a_foreign_window_appears_while_it_waits(tmp_path):
    recover(tmp_path, expect=1, SERVE_OK="1", SERVE_KIT=f"{tmp_path}/kit/candidate")
    assert "is not a known-good start" in log_text(tmp_path) and exists(tmp_path, "production/experiment")


def test_recover_first_disarms_a_production_watchdog_of_another_kit(tmp_path):
    setup = (CANDIDATE + 'mkdir -p "$HOME/.config/systemd/user"; '
             'echo "ExecStart=/bin/bash $R/kit/candidate/window.sh watchdog" > "$HOME/.config/systemd/user/dsv41-watchdog.service"; '
             'echo "$R/kit/candidate" > "$R/state/armed"\n')
    recover(tmp_path, setup, expect=0, SERVE_OK="1", WATCHDOG_SERVES="1")
    log = calls(tmp_path)
    assert log.index("systemctl --user disable --now dsv41-watchdog.timer") < log.index(
        "restore watchdog-recovery lil-20261227T100000Z")
    assert "disarmed the production watchdog" in log_text(tmp_path)


def test_recover_waits_for_a_departing_serve_before_it_installs(tmp_path):
    recover(tmp_path, 'touch "$R/state/serve"\n', expect=1)
    assert "a serve unit runs with no open window" in log_text(tmp_path)
    assert not any(c.startswith(("local_fn", "arm")) for c in calls(tmp_path))


def test_recover_without_an_experiment_clears_a_stale_recovering_marker(tmp_path):
    recover(tmp_path, 'rm -f "$EXP"; touch "$R/production/recovering"\n', expect=0)
    assert not exists(tmp_path, "production/recovering") and "recovery_disable" in calls(tmp_path)


def test_recover_never_certifies_a_manual_start_even_of_the_same_kit(tmp_path):
    recover(tmp_path, 'make_window "$KIT" ""\n', expect=0, SERVE_OK="1", WATCHDOG_SERVES="1")
    assert "restore watchdog-recovery lil-20261227T100000Z" in calls(tmp_path)


def test_recover_cleanup_closes_the_experiment_before_disabling_its_units(tmp_path):
    recover(tmp_path, 'make_window "$KIT" auto\n', expect=1, DISABLE_RC="1")
    assert not exists(tmp_path, "production/experiment")  # closed; the retry only disables the units
    recover(tmp_path, 'rm -f "$EXP"\n', expect=0)
    assert calls(tmp_path).count("recovery_disable") == 2


def test_recover_only_from_the_known_good_kit(tmp_path):
    recover(tmp_path, 'KIT=$R/kit/other\n', expect=0)
    assert "is not the known-good kit" in log_text(tmp_path)
    assert not any(c.startswith("restore") for c in calls(tmp_path))


ADOPTING = 'printf "adopting=%s\\nadopt_token=t1\\n" "{kit}" >> "$EXP"\n'


def test_recover_finishes_a_committed_adoption(tmp_path):
    setup = (known_good("$R/kit/candidate") + 'echo adopt=t1 >> "$KG"; echo "$R/kit/candidate" > "$R/state/armed"\n'
             + ADOPTING.format(kit="$R/kit/candidate"))
    recover(tmp_path, setup, expect=0)
    assert "finished the adoption" in log_text(tmp_path) and not exists(tmp_path, "production/experiment")
    assert not any(c.startswith(("restore", "arm")) for c in calls(tmp_path))


def test_recover_retries_a_committed_adoption_whose_watchdog_is_not_running(tmp_path):
    setup = (known_good("$R/kit/candidate") + 'echo adopt=t1 >> "$KG"; rm "$R/state/armed"\n'
             + ADOPTING.format(kit="$R/kit/candidate"))
    recover(tmp_path, setup, expect=1)
    assert "watchdog is not running" in log_text(tmp_path) and exists(tmp_path, "production/experiment")


@pytest.mark.parametrize("kit", ["$KIT", "$R/kit/candidate"])
def test_recover_rolls_back_an_adoption_that_did_not_commit(tmp_path, kit):
    # Same kit: the old record already names it, but carries no token. Two kits: the record is still the old one.
    setup = CANDIDATE.replace("$R/kit/candidate", kit) + 'rm "$R/state/armed"\n' + ADOPTING.format(kit=kit)
    recover(tmp_path, setup, expect=0, SERVE_OK="1", WATCHDOG_SERVES="1")
    assert "was not committed" in log_text(tmp_path) and "recovered: known-good" in log_text(tmp_path)
    assert "restore watchdog-recovery lil-20261227T100000Z" in calls(tmp_path)
    assert not exists(tmp_path, "production/experiment")


# --- P0-1: adopt ----------------------------------------------------------------------------------

ADOPT = RECOVER + 'KIT=$R/kit/candidate; SELF=$KIT/window.sh; mkdir -p "$KIT"; keep_blocked() { echo "${BLOCKED:-}"; }\n'


@pytest.mark.parametrize(("setup", "env", "message"), [
    ("", {}, "no candidate window"),
    ('make_window "$R/kit/other" ""; ', {}, "was not started by this kit"),
    ('make_window "$KIT" ""; rm "$R/windows/lil-20261227T100000Z/kept"; ', {}, "is not kept"),
    ('make_window "$KIT" ""; ', {"BLOCKED": "candidate /health is not ok"}, "not adopting"),
    ('make_window "$KIT" ""; touch "$R/state/recovery-running"; ', {}, "a recovery is running"),
    ('make_window "$KIT" ""; touch "$R/production/recovering"; ', {}, "a recovery is in progress"),
])
def test_adopt_refuses(tmp_path, setup, env, message):
    r = bash(tmp_path, ADOPT + setup + "cmd_experiment_adopt", **env)
    assert r.returncode == 1 and message in r.stderr
    assert not any(c.startswith("arm") for c in calls(tmp_path))


def test_adopt_records_itself_then_arms_the_candidate_and_closes(tmp_path):
    r = bash(tmp_path, ADOPT + 'make_window "$KIT" ""; '
                               'cmd_arm() { call arm "$(grep -c adopting= "$EXP")"; }; cmd_experiment_adopt')
    assert r.returncode == 0, r.stderr
    assert "arm 1" in calls(tmp_path)  # the adoption was on record when the arm changed
    assert "recovery_disable" in calls(tmp_path) and not exists(tmp_path, "production/experiment")


def test_adopt_with_the_real_arm_publishes_the_candidate_record_with_its_token(tmp_path):
    r = bash(tmp_path, ADOPT + 'make_window "$KIT" ""; cmd_experiment_adopt', REAL_ARM="1")
    assert r.returncode == 0, r.stderr
    record = (tmp_path / "production" / "known-good").read_text()
    assert f"kit={tmp_path}/kit/candidate" in record and "adopt=" in record and "adopt=\n" not in record
    assert (tmp_path / "state" / "armed").read_text().strip() == f"{tmp_path}/kit/candidate"
    assert not any(c.startswith(("local_fn", "peer_fn")) for c in calls(tmp_path))  # verified, not reinstalled


@pytest.mark.parametrize(("env", "message", "enabled"), [
    ({"ENABLE_RC": "1"}, "watchdog timer not enabled and running", False),
    ({"BLOCK_AT": "2"}, "adoption not committed", False),  # the candidate failed before the commit
    ({"BLOCK_AT": "3"}, "watchdog timer not enabled and running", True),  # ... after the enable, before publishing
])
def test_an_interrupted_adoption_keeps_the_old_record_and_recovery_rolls_it_back(tmp_path, env, message, enabled):
    blocked = ('keep_blocked() { echo x >> "$R/state/checks"; '
               '[[ $(wc -l < "$R/state/checks") -ne ${BLOCK_AT:-0} ]] || echo "the window is aborting"; }; ')
    r = bash(tmp_path, ADOPT + blocked + 'make_window "$KIT" ""; cmd_experiment_adopt', REAL_ARM="1", **env)
    assert r.returncode == 1 and message in r.stderr
    log = calls(tmp_path)
    enable, disable = "systemctl --user enable --now dsv41-watchdog.timer", "systemctl --user disable --now dsv41-watchdog.timer"
    if enabled:  # the candidate was armed for a moment: the failure disarms it again
        assert disable in log[log.index(enable):]
    assert (tmp_path / "production" / "known-good").read_text().startswith(f"kit={tmp_path}/kit/known\n")
    marker = (tmp_path / "production" / "experiment").read_text()
    assert f"adopting={tmp_path}/kit/candidate" in marker
    assert not exists(tmp_path, "state/armed")  # the candidate is not left armed next to the recovery
    # The recovery deadline then runs from the known-good kit and rolls the adoption back.
    recover(tmp_path, 'rm -f "$R/calls"\n', expect=0, REAL_ARM="1", SERVE_OK="1", WATCHDOG_SERVES="1")
    assert "was not committed" in log_text(tmp_path) and "recovered: known-good" in log_text(tmp_path)
    assert (tmp_path / "state" / "armed").read_text().strip() == f"{tmp_path}/kit/known"


def test_adopt_refuses_to_retoken_a_committed_adoption(tmp_path):
    setup = (known_good("$R/kit/candidate") + 'echo adopt=t1 >> "$KG"; '
             + ADOPTING.format(kit="$R/kit/candidate").strip() + '; make_window "$KIT" ""; ')
    r = bash(tmp_path, ADOPT + setup + "cmd_experiment_adopt", REAL_ARM="1")
    assert r.returncode == 1 and "already committed" in r.stderr
    assert "adopt_token=t1" in (tmp_path / "production" / "experiment").read_text()
    assert not any("dsv41-watchdog.timer" in c for c in calls(tmp_path))
    recover(tmp_path, 'KIT=$R/kit/known; echo "$R/kit/candidate" > "$R/state/armed"\n', expect=0)  # experiment end
    assert "finished the adoption" in log_text(tmp_path)


def test_arm_refuses_a_config_the_install_would_not_write(tmp_path):
    r = bash(tmp_path, RECOVER + 'make_window "$R/kit/candidate" ""; KIT=$R/kit/candidate; '
                                 'DSV41_ADOPT=t1; ADOPT_LABEL=lil-20261227T100000Z; cmd_arm', REAL_ARM="1", HEAD_CFG="x")
    assert r.returncode == 1 and "could not prepare the known-good record" in r.stderr
    r = bash(tmp_path, 'CFG=edited; ' + RECOVER + 'make_window "$R/kit/candidate" ""; KIT=$R/kit/candidate; '
                       'DSV41_ADOPT=t1; ADOPT_LABEL=lil-20261227T100000Z; cmd_arm', REAL_ARM="1", HEAD_CFG="edited")
    assert r.returncode == 1 and "not the one install writes" in r.stderr


def test_a_retried_adoption_keeps_one_adoption_record(tmp_path):
    body = ADOPT + 'make_window "$KIT" ""; cmd_arm() { return 1; }; '
    bash(tmp_path, body + "cmd_experiment_adopt")
    bash(tmp_path, body.replace('make_window "$KIT" ""; ', "") + "cmd_experiment_adopt")
    marker = (tmp_path / "production" / "experiment").read_text()
    assert marker.count("adopting=") == 1 and marker.count("adopt_token=") == 1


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


def test_rate_rule_takes_no_baseline_from_before_arming():
    mw = load_memwatch()
    rule = mw.RateRule(5, 2)
    assert not rule.observe(0.0, 11 * GIB, armed=False)  # last startup sample
    assert not rule.observe(0.5, 9.5 * GIB, armed=True)  # first armed sample: baseline only
    assert not rule.observe(1.0, 8.0 * GIB, armed=True)  # one crossing
    assert rule.observe(1.5, 6.5 * GIB, armed=True)  # two consecutive crossings, both after arming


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
    ("fence-failed", True, True), ("abort-step-start-failed", False, False),
])
def test_a_failed_candidate_starts_recovery_at_once(tmp_path, reason, open_, starts):
    r = bash(tmp_path, ('touch "$EXP"; ' if open_ else "") + f"systemctl() {{ call systemctl \"$@\"; }}; "
                                                              f"experiment_failed {reason}")
    assert r.returncode == 0
    assert ("systemctl --user start --no-block dsv41-recovery.service" in calls(tmp_path)) is starts


# --- P0-4: the client gate, night stop and resume; P0-2: inspect ----------------------------------

GATE = known_good() + r"""
S=$R/windows/lil-20261227T100000Z
mkdir -p "$S"; echo lil-20261227T100000Z > "$LABEL_FILE"; echo "$KIT" > "$S/kit"; touch "$S/kept"
window_boot() { echo "${BOOT:-this}"; }
closing() { return 1; }
candidate_healthy() { [[ -z ${UNHEALTHY:-} ]]; }
systemctl() {  # the gate units are active while state/gate exists
    call systemctl "$@"
    case "$*" in
        *stop\ dsv41-ingress.socket*) [[ -n ${STUCK:-} ]] || rm -f "$R/state/gate" "$R/state/listening" ;;
        *show\ dsv41-ingress.socket*|*show\ dsv41-ingress.service*) if [[ -e $R/state/gate ]]; then echo active; else echo inactive; fi ;;
        *show\ dsv41-lil-r0.service*) echo "${R0:-active}" ;;
        *show*) echo inactive ;;
        *list-jobs*) [[ -z ${JOBS:-} ]] || echo "$JOBS" ;;
    esac
}
systemd-run() { call systemd-run "$@"; [[ $* != *dsv41-ingress* ]] || { touch "$R/state/gate"; echo l > "$R/state/listening"; }; }
curl() { [[ $* != */metrics ]] || return 0; [[ $* == *:8012/health* && -e $R/state/gate && -z ${GATE_BROKEN:-} ]] && echo '{"status":"ok"}'; }
flock() { call flock "$@"; [[ -z ${BENCH_HELD:-} || ( $* != "-n 6" && $* != "-n 8" ) ]]; }  # the bench lock is held
"""


@pytest.mark.parametrize(("setup", "message"), [
    ('touch "$INHIBIT"; ', "automatic starts are off"),
    ('touch "$EXP"; ', "an experiment is open"),
    ('sed -i.b "s|^kit=.*|kit=/elsewhere|" "$KG"; ', "not the known-good kit"),
    ('sed -i.b "s|^argv=.*|argv=0|" "$KG"; ', "other serving arguments"),
    ('rm "$LABEL_FILE"; ', "no window is open"),
    ('echo /other > "$S/kit"; ', "not started by this kit"),
    ('rm "$S/kept"; ', "is not kept"),
    ('touch "$S/aborting"; ', "is not kept"),
    ('BOOT=earlier; ', "not opened in this boot"),
    ('UNHEALTHY=1; ', "/health is not ok"),
    ('R0=inactive; ', "rank 0 is not active"),
    ('touch "$S/.bench.lock"; BENCH_HELD=1; ', "a bench of window"),
])
def test_gate_stays_closed_and_closes_when_anything_blocks_it(tmp_path, setup, message):
    r = bash(tmp_path, GATE + 'touch "$R/state/gate"; echo l > "$R/state/listening"; ' + setup
             + 'ingress_blocked; ingress_sync')
    assert r.returncode == 0, r.stderr
    assert message in r.stdout
    assert not exists(tmp_path, "state/gate") and not exists(tmp_path, "state/listening")
    assert not any("dsv41-ingress" in c for c in calls(tmp_path) if c.startswith("systemd-run"))


def test_gate_opens_once_for_the_kept_healthy_known_good_arm(tmp_path):
    r = bash(tmp_path, GATE + 'ingress_blocked; ingress_sync; ingress_sync')
    assert r.returncode == 0, r.stderr
    assert r.stdout == ""
    runs = [c for c in calls(tmp_path) if c.startswith("systemd-run")]
    assert len(runs) == 1  # the second sync sees it open and listening
    assert "--socket-property=ListenStream=127.0.0.1:8012" in runs[0]
    assert "--socket-property=BindsTo=dsv41-lil-r0.service" in runs[0] and "-p BindsTo=dsv41-lil-r0.service" in runs[0]
    assert runs[0].endswith("/usr/lib/systemd/systemd-socket-proxyd 127.0.0.1:8002")


def test_a_gate_that_opens_but_does_not_serve_is_closed_again(tmp_path):
    r = bash(tmp_path, GATE + 'GATE_BROKEN=1; ingress_sync')
    assert r.returncode == 1 and "health failed through it" in r.stderr
    assert not exists(tmp_path, "state/gate")


def test_a_released_bench_lock_does_not_block_the_gate(tmp_path):
    r = bash(tmp_path, GATE + 'touch "$S/.bench.lock"; ingress_blocked')
    assert r.returncode == 0 and r.stdout == ""


def test_a_gate_that_neither_serves_nor_closes_says_so(tmp_path):
    r = bash(tmp_path, GATE + 'GATE_BROKEN=1; STUCK=1; ingress_sync')
    assert r.returncode == 1 and "did NOT close" in r.stderr and "closed again" not in r.stderr


def test_gate_status_names_the_reason_once(tmp_path):
    r = bash(tmp_path, GATE + 'touch "$EXP"; cmd_ingress status')
    assert r.returncode == 0, r.stderr
    assert r.stdout.rstrip().endswith("may open: no (an experiment is open)")
    r = bash(tmp_path, GATE + 'rm "$EXP"; cmd_ingress status')
    assert r.stdout.rstrip().endswith("may open: yes")


def test_gate_close_fails_while_the_port_still_listens(tmp_path):
    r = bash(tmp_path, GATE + 'touch "$R/state/gate"; echo l > "$R/state/listening"; STUCK=1; ingress_close', )
    assert r.returncode != 0
    r = bash(tmp_path, GATE + 'echo l > "$R/state/listening"; STUCK=1; cmd_ingress close')
    assert r.returncode == 1 and "did not close" in r.stderr
    assert "systemctl --user stop dsv41-ingress.socket dsv41-ingress.service" in calls(tmp_path)


def test_a_hand_started_fence_closes_the_gate_first_and_refuses_when_it_cannot(tmp_path):
    body = FACTS + 'rm -f "$KG"; '
    r = bash(tmp_path, body + 'cmd_fence')
    assert r.returncode == 0, r.stderr
    log = calls(tmp_path)
    assert log.index("systemctl --user stop dsv41-ingress.socket dsv41-ingress.service") < next(
        i for i, c in enumerate(log) if c.startswith("systemd-run --user --collect --unit dsv41-lil-deadline"))
    (tmp_path / "windows" / "current").unlink()
    (tmp_path / "calls").unlink()
    r = bash(tmp_path, body + 'ss() { echo LISTEN; }; cmd_fence')
    assert r.returncode == 3 and "client gate did not close" in r.stderr
    assert not any(c.startswith("systemd-run") for c in calls(tmp_path))


def test_an_automatic_fence_refuses_after_a_night_stop(tmp_path):
    r = bash(tmp_path, FACTS + 'echo "$KIT" > "$R/state/armed"; touch "$INHIBIT"; DSV41_AUTO=1; cmd_fence')
    assert r.returncode == 3 and "starts are off for this boot" in r.stderr
    r = bash(tmp_path, FACTS + 'rm -f "$KG"; touch "$INHIBIT"; cmd_fence')  # a hand-started fence too
    assert r.returncode == 3 and "starts are off for this boot" in r.stderr


def test_an_automatic_fence_also_requires_a_closed_gate(tmp_path):
    r = bash(tmp_path, FACTS + 'echo "$KIT" > "$R/state/armed"; DSV41_AUTO=1; ss() { echo LISTEN; }; cmd_fence')
    assert r.returncode == 3 and "client gate did not close" in r.stderr


@pytest.mark.parametrize("cmd", ["cmd_experiment_begin", "cmd_arm"])
def test_arm_and_experiment_begin_refuse_after_a_night_stop(tmp_path, cmd):
    r = bash(tmp_path, SYSTEMCTL + known_good() + ARMED + f'KIT=$R/kit/known; touch "$INHIBIT"; {cmd}')
    assert r.returncode == 1 and "resume' first" in r.stderr


def test_restore_closes_the_gate_before_stopping_the_candidate(tmp_path):
    r = bash(tmp_path, GATE + 'touch "$R/state/gate"; echo l > "$R/state/listening"; bind_window; '
                              'stop_candidate() { call stop_candidate; return 1; }; experiment_failed() { :; }; '
                              'release_cache() { :; }; restore_locked test')
    assert r.returncode == 1  # the stub candidate never stops; the gate is closed regardless
    log = calls(tmp_path)
    assert log.index("systemctl --user stop dsv41-ingress.socket dsv41-ingress.service") < log.index("stop_candidate")


def test_bench_refuses_with_the_gate_open_before_taking_the_bench_lock(tmp_path):
    r = bash(tmp_path, GATE + 'echo l > "$R/state/listening"; cmd_bench')
    assert r.returncode == 1 and "client gate is open" in r.stderr
    assert not exists(tmp_path, "windows/lil-20261227T100000Z/.bench.lock")
    assert "flock -n 6" not in calls(tmp_path)


BENCH = 'KIT=$R/fakekit; mkdir -p "$KIT"; /usr/bin/python3() { call bench; if [[ -n ${OPEN_DURING:-} ]]; then echo l > $R/state/listening; fi; }; '


def test_bench_holds_the_bench_lock_and_fails_when_the_gate_opened_meanwhile(tmp_path):
    r = bash(tmp_path, GATE + BENCH + 'cmd_bench')
    assert r.returncode == 0, r.stderr
    log = calls(tmp_path)
    assert log.index("flock -n 6") < log.index("bench")  # taken before bench.py starts (and inherited by it)
    r = bash(tmp_path, GATE + BENCH + 'cmd_bench', OPEN_DURING="1")
    assert r.returncode == 1 and "may hold client requests" in r.stderr


def test_a_second_bench_of_the_window_is_refused(tmp_path):
    r = bash(tmp_path, GATE + BENCH + 'cmd_bench', BENCH_HELD="1")
    assert r.returncode == 1 and "another bench" in r.stderr
    assert "bench" not in calls(tmp_path)


def test_experiment_begin_closes_the_gate_before_disarming(tmp_path):
    r = bash(tmp_path, SYSTEMCTL + known_good() + ARMED + "cmd_experiment_begin 2h")
    assert r.returncode == 0, r.stderr
    log = calls(tmp_path)
    close = log.index("systemctl --user stop dsv41-ingress.socket dsv41-ingress.service")
    assert close < log.index("systemctl --user disable --now dsv41-watchdog.timer")


def test_the_watchdog_starts_nothing_after_a_night_stop(tmp_path):
    r = bash(tmp_path, FACTS + 'touch "$INHIBIT"; wd_note() { echo "$*"; }; cmd_watchdog')
    assert r.returncode == 0 and "automatic starts are off" in r.stdout
    assert not any(c.startswith(("systemd-run", "peer")) for c in calls(tmp_path))


NIGHT = GATE + r"""
wait_check_done() { :; }
flare_procs() { echo "${PROCS:-none}"; }
cmd_restore() { call restore "$@"; }
present() { [[ -n ${PRESENT:-} ]]; }
"""


@pytest.mark.parametrize(("env", "message"), [({"PROCS": "running"}, "flare process still runs"),
                                             ({"PRESENT": "1"}, "still running or queued; night not confirmed"),
                                             ({"JOBS": "12 dsv41-lil-deadline.service start waiting"},
                                              "jobs are pending: dsv41-lil-deadline.service")])
def test_night_is_not_confirmed_while_anything_still_runs(tmp_path, env, message):
    r = bash(tmp_path, NIGHT + 'cmd_night', **env)
    assert r.returncode == 1 and message in r.stderr


def test_night_waits_without_holding_the_window_lock(tmp_path):
    r = bash(tmp_path, NIGHT + 'cmd_restore() { call restore "$@"; lock_wait 1; }; '
                               'night_busy() { if [[ -e /dev/fd/9 ]]; then call fd9-held; fi; }; cmd_night')
    assert r.returncode == 0, r.stderr
    assert "restore night" in calls(tmp_path) and "fd9-held" not in calls(tmp_path)


def test_night_refuses_during_an_experiment(tmp_path):
    r = bash(tmp_path, NIGHT + 'touch "$EXP"; cmd_night')
    assert r.returncode == 1 and "an experiment is open" in r.stderr
    assert not exists(tmp_path, "state/inhibit")


def test_night_inhibits_stops_the_timer_without_disabling_closes_the_gate_and_stops_serving(tmp_path):
    r = bash(tmp_path, NIGHT + 'touch "$R/state/gate"; echo l > "$R/state/listening"; cmd_night')
    assert r.returncode == 0, r.stderr
    assert "systemctl --user stop dsv41-watchdog.timer" in calls(tmp_path)
    log = calls(tmp_path)
    assert exists(tmp_path, "state/inhibit")
    assert "systemctl --user stop dsv41-watchdog.timer" in log
    assert not any("disable" in c for c in log)
    assert log.index("systemctl --user stop dsv41-ingress.socket dsv41-ingress.service") < log.index("restore night")
    assert not exists(tmp_path, "state/listening")


def test_resume_lifts_the_inhibitor_and_starts_the_enabled_timer(tmp_path):
    body = NIGHT + 'touch "$INHIBIT"; '
    r = bash(tmp_path, body + 'cmd_resume')
    assert r.returncode == 0, r.stderr
    assert not exists(tmp_path, "state/inhibit")
    assert "systemctl --user start dsv41-watchdog.timer" in calls(tmp_path)


def test_inspect_refuses_while_serving_and_writes_one_json_per_rank(tmp_path):
    cores = '"$R/cores/a/model.safetensors" "$R/cores/b/model.safetensors"'
    r = bash(tmp_path, f'present() {{ return 1; }}; flare_procs() {{ echo running; }}; cmd_inspect "$R/out" {cores}')
    assert r.returncode == 1 and "only while serving is stopped" in r.stderr
    r = bash(tmp_path, f'present() {{ return 1; }}; echo lil-x > "$LABEL_FILE"; cmd_inspect "$R/out" {cores}')
    assert r.returncode == 1 and "is open" in r.stderr
    (tmp_path / "windows" / "current").unlink()
    ok = ('present() { return 1; }; flare_procs() { echo none; }; peer() { call peer "$@"; echo "{}"; }; '
          'BIN=fakeflare; fakeflare() { call flare "$@"; echo "{}"; }; ')
    r = bash(tmp_path, ok + f'/usr/bin/python3() {{ return 1; }}; cmd_inspect "$R/out" {cores}')
    assert r.returncode == 1 and "is not JSON" in r.stderr
    assert not list((tmp_path / "out").glob("inspect-*"))  # nothing published
    r = bash(tmp_path, ok + f'/usr/bin/python3() {{ :; }}; cmd_inspect "$R/out" {cores}')
    assert r.returncode == 0, r.stderr
    log = calls(tmp_path)
    head = next(c for c in log if c.startswith("flare "))
    worker = next(c for c in log if c.startswith("peer fakeflare"))
    assert "--rank 0" in head and "/cores/a/" in head and "--rank 1" in worker and "/cores/b/" in worker
    assert "--config" in head and "--all --json" in head
    (pub,) = (tmp_path / "out").glob("inspect-2*")  # one folder, published by one rename
    assert (pub / "inspect-rank0.json").exists() and (pub / "inspect-rank1.json").exists()
