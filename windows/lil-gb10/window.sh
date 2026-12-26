#!/usr/bin/env bash
# Window controller for the LIL 2.65 bpw GB10 control core on Flare v0.7.11 (2x DGX Spark, TP2).
# Runs on the head (spark1) as nvidia, from a staged copy of the kit (never from a checkout).
#
# Commands:
#   install        both nodes: Flare v0.7.11 release binary, publisher profile, config (no downtime)
#   preflight      read-only checks on both nodes (no downtime)
#   window         the whole window, run inside the transient unit dsv41-lil-window:
#                  fence, download, wait-download, start, wait-ready, identity, smoke, bench, restore;
#                  any failed step aborts (which restores GLM T)
#   serve          (unit dsv41-lil-serve) fence and download when no window is open, then
#                  wait-download, start, wait-ready, identity, smoke, keep, bench. The candidate stays serving and GLM
#                  stays stopped. A failed step before keep aborts (which restores GLM T); a failed
#                  bench after keep is only logged, so a working server is not torn down
#   keep           start the health supervisor, disarm the dead-man timer, mark the window kept
#   supervise LABEL  (unit dsv41-lil-supervise) after keep, restore GLM T when a rank, the head
#                  watchdog or /health stays down; exits when the window closes
#   fence [SECS]   arm the dead-man restore, disarm the GLM healers, stop GLM T on both ranks
#   download | wait-download | start | wait-ready | identity | smoke | bench   single steps
#   stop           stop both candidate ranks and confirm their processes are gone on both nodes
#   restore        stop the candidate; with GLM_RETURN=1 also restore GLM T and re-arm its healers
#                  (GLM_RETURN=0, the owner's choice since 2026-12-26: GLM is never started)
#   abort REASON [LABEL]  record REASON, then restore; LABEL binds the abort to one window
#   render RANK CORE      print the serving argv for a rank (used by start, identity and tests)
#
# Safety model: one flock serialises every state change and is held through the whole fence and
# restore. Restore never starts GLM until the candidate is confirmed gone on both nodes. Each
# rank is bound (BindsTo) to its own node's memory watchdog and capped at RANK_MAX_S, so it
# cannot outlive the watchdog. GLM's owner unit stays enabled, so a reboot of the
# head starts GLM; the worker rank may outlive it (RANK_MAX_S=infinity), so run `window.sh restore`.
set -euo pipefail
KIT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SELF="$KIT/window.sh"
set -a
# shellcheck source-path=SCRIPTDIR source=window.conf
source "$KIT/window.conf"
set +a
LABEL_FILE="$R/windows/current"
SSH_IN=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
CANDIDATE="$R/bin/.*/flare run"
GLM_PROC="$GLM_ROOT/.*/flare run"
STATE=""
LABEL=""

log() {  # best effort: a full disk must never stop an abort
    local line
    line="[$(date -u +%FT%TZ)] $*"
    printf '%s\n' "$line" >&2 || true
    if [[ -n $STATE && -d $STATE ]]; then printf '%s\n' "$line" >> "$STATE/controller.log" 2>/dev/null || true; fi
}
die() { log "FAIL: $*"; exit 1; }
here() { "$@"; }
peer() { "${SSH_IN[@]}" -n "$WORKER" "$(printf '%q ' "$@")"; }
peer_in() { "${SSH_IN[@]}" "$WORKER" "$(printf '%q ' "$@")"; }  # forwards stdin
peer_probe() {  # peer, retried on ssh transport failure (255) only
    local i rc
    for i in 1 2 3; do
        rc=0; peer "$@" || rc=$?
        [[ $rc == 255 ]] || return "$rc"
        sleep 5
    done
    return 255
}
peer_fn() {  # FUNC: run a function of this file on the worker with window.conf loaded there
    { printf 'set -a\n'; cat "$KIT/window.conf"; printf 'set +a\n'; declare -f "$1"; echo "$1"; } \
        | "${SSH_IN[@]}" "$WORKER" bash -s
}

procs() {  # WHERE PATTERN -> none | running | unknown (an ssh or pgrep error is never "none")
    local rc=0
    "$1" pgrep -u "$CLUSTER_USER" -f "$2" >/dev/null || rc=$?
    case $rc in 0) echo running ;; 1) echo none ;; *) echo unknown ;; esac
}
unit_state() {  # WHERE UNIT -> ActiveState, or "unknown" when it cannot be read
    local out
    out=$("$1" systemctl --user show "$2" -p ActiveState --value 2>/dev/null) && [[ -n $out ]] || out=unknown
    echo "$out"
}
stopped() { [[ $1 == inactive || $1 == failed ]]; }

lock_wait() { exec 9>"$R/windows/.lock"; flock -w "$1" 9; }
lock_free() { ( exec 8>"$R/windows/.lock" && flock -n 8 ) 2>/dev/null; }  # nobody holds the lock now

bind_window() {  # [LABEL] -> sets LABEL and STATE; fails if that window is not the open one
    local current=""
    if [[ -s $LABEL_FILE ]]; then current=$(cat "$LABEL_FILE"); fi
    LABEL=${1:-$current}
    [[ -n $LABEL && $LABEL == "$current" ]] || return 1
    STATE="$R/windows/$LABEL"
    [[ -d $STATE ]]
}
need_window() { bind_window || die "no open window"; }

common_argv() {
    printf '%s\n' --prestaged --tensor-parallel "$TENSOR_PARALLEL" --deployment "$DEPLOYMENT" \
        --rendezvous "$HEAD_FABRIC:$RENDEZVOUS_PORT" --config "$R/config.toml" --gpus 0 \
        --host 127.0.0.1 --port "$API_PORT" --served-model-name "$SERVED_NAME" \
        --max-concurrency "$MAX_CONCURRENCY" --memory-limit "$MEMORY_LIMIT" --kv-cache-limit memory \
        --embedding-table-storage disk --embedding-table-cache-size "$EMBED_CACHE" \
        --core-cache "$R/cores" --publisher-keys "$R/lil-publisher.json" --trust-store "$R/trust.toml" \
        --verify-weights --offline \
        --dangerously-accept-publisher "$PUBLISHER_NS" --dangerously-approve-key "$PUBLISHER_KEY_FPR"
}

render() {  # RANK CORE -> one argv element per line; each rank serves its own rank-local core
    local rank=${1:-} core=${2:-}
    [[ $rank == 0 || $rank == 1 ]] || die "rank must be 0 or 1"
    [[ $core == /* ]] || die "rank $rank needs an absolute core path"
    printf '%s\n' "$BIN" run "$core" --rank "$rank"
    common_argv
}

install_node() {  # runs on each node with window.conf in the environment
    set -euo pipefail
    mkdir -p "$R/bin" "$R/cores" "$R/hf" "$R/windows"
    if [[ ! -x $BIN ]]; then
        local tmp
        tmp=$(mktemp -d "$R/bin/.dl.XXXXXX")
        curl -fsSL --retry 3 -o "$tmp/flare.tgz" "$FLARE_URL"
        echo "$FLARE_TGZ_SHA256  $tmp/flare.tgz" | sha256sum -c --quiet -
        tar -xzf "$tmp/flare.tgz" -C "$tmp"
        echo "$FLARE_EXE_SHA256  $tmp/flare/flare" | sha256sum -c --quiet -
        mv -T "$tmp/flare" "$(dirname "$BIN")"
        rm -rf "$tmp"
    fi
    echo "$FLARE_EXE_SHA256  $BIN" | sha256sum -c --quiet -
    if [[ ! -s $R/lil-publisher.json ]]; then
        curl -fsSL --retry 3 -o "$R/.publisher.tmp" \
            "https://huggingface.co/$REPO/resolve/$REVISION/publisher.json"
        echo "$PUBLISHER_JSON_SHA256  $R/.publisher.tmp" | sha256sum -c --quiet -
        mv "$R/.publisher.tmp" "$R/lil-publisher.json"
    fi
    echo "$PUBLISHER_JSON_SHA256  $R/lil-publisher.json" | sha256sum -c --quiet -
    printf '[paths]\nhub_cache = "%s"\ncore_cache = "%s"\n' "$R/hf" "$R/cores" > "$R/.config.tmp"
    mv "$R/.config.tmp" "$R/config.toml"
    printf '%s ok\n' "$(hostname)"
}

cmd_install() {
    mkdir -p "$R/windows"
    lock_wait 60 || die "another controller command holds the lock"
    [[ -s $KIT/tokenizer.json ]] || die "stage tokenizer.json next to window.sh (it is not in Git)"
    [[ $(sha256sum "$KIT/tokenizer.json" | cut -d' ' -f1) == "$TOKENIZER_SHA256" ]] || die "tokenizer digest"
    install -m 0644 "$KIT/tokenizer.json" "$R/.tokenizer.tmp"
    mv "$R/.tokenizer.tmp" "$R/tokenizer.json"
    install_node
    peer_fn install_node
}

node_facts() {  # printed by both nodes; every probe failure prints ERR, never an empty value
    local v rc
    v=$(sha256sum "$BIN" | cut -d' ' -f1) || v=ERR; echo "bin=${v:-ERR}"
    v=$(uname -r) || v=ERR; echo "kernel=${v:-ERR}"
    v=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader) || v=ERR; echo "driver=${v:-ERR}"
    v=$(cat /proc/sys/vm/min_free_kbytes) || v=ERR; echo "min_free_kbytes=${v:-ERR}"
    v=$(df -BG --output=avail "$R" | tail -1 | tr -dc 0-9) || v=ERR; echo "disk_free_gb=${v:-ERR}"
    v=$(du -s -BG "$R/cores" "$R/hf" | awk '{s += $1 + 0} END {print s + 0}') || v=ERR; echo "cores_gb=${v:-ERR}"
    v=$(sha256sum "$R/lil-publisher.json" | cut -d' ' -f1) || v=ERR; echo "publisher=${v:-ERR}"
    v=$(sha256sum "$R/config.toml" | cut -d' ' -f1) || v=ERR; echo "config=${v:-ERR}"
    rc=0; pgrep -u "$CLUSTER_USER" -f "$R/bin/.*/flare (run|download)" >/dev/null || rc=$?
    case $rc in 0) echo stray=1 ;; 1) echo stray=0 ;; *) echo stray=ERR ;; esac
    if v=$(systemctl --user list-units --all --plain --no-legend 'dsv41-lil-*'); then
        echo "units=$(grep -c . <<<"$v" || true)"
    else
        echo units=ERR
    fi
}

cmd_preflight() {
    local head worker k side free used
    head=$(node_facts)
    worker=$(peer_fn node_facts) || die "worker facts unavailable"
    printf 'head:\n%s\nworker:\n%s\n' "$head" "$worker"
    for side in "$head" "$worker"; do
        ! grep -q '=ERR$' <<<"$side" || die "a probe failed: $(grep '=ERR$' <<<"$side" | paste -sd' ')"
        grep -qx "bin=$FLARE_EXE_SHA256" <<<"$side" || die "flare executable digest"
        grep -qx "publisher=$PUBLISHER_JSON_SHA256" <<<"$side" || die "publisher profile digest"
        grep -qx "min_free_kbytes=$MIN_FREE_KBYTES" <<<"$side" || die "vm.min_free_kbytes is not $MIN_FREE_KBYTES"
        free=$(sed -n 's/^disk_free_gb=//p' <<<"$side"); used=$(sed -n 's/^cores_gb=//p' <<<"$side")
        (( free + used >= DISK_NEED_GB )) || die "disk: ${free}G free + ${used}G downloaded < ${DISK_NEED_GB}G"
        grep -qx 'stray=0' <<<"$side" || die "a candidate flare process is already running"
        grep -qx 'units=0' <<<"$side" || die "a dsv41-lil unit is still loaded"
    done
    for k in kernel driver config; do
        [[ $(grep "^$k=" <<<"$head") == "$(grep "^$k=" <<<"$worker")" ]] || die "nodes differ on $k"
    done
    [[ ! -s $LABEL_FILE ]] || die "window $(cat "$LABEL_FILE") is open or stale; run restore first"
    if [[ $GLM_RETURN == 1 ]]; then
        [[ $(unit_state here b12x-flare-production.service) == active ]] || die "GLM owner is not active"
        systemctl --user is-enabled --quiet b12x-flare-production.service || die "GLM owner is not enabled (reboot safety)"
        glm_healthy || die "GLM /health is not ok"
    else
        log "GLM_RETURN=0: GLM is never started; its health checks are skipped"
    fi
    [[ $(sha256sum "$R/tokenizer.json" | cut -d' ' -f1) == "$TOKENIZER_SHA256" ]] || die "tokenizer digest"
    "$BIN" --version
    log "preflight ok"
}

glm_healthy() {
    curl -fsS -m 10 "http://127.0.0.1:8001/health" 2>/dev/null \
        | /usr/bin/python3 -c 'import json, sys; sys.exit(json.load(sys.stdin).get("status") != "ok")'
}

glm_stopped() {  # every probe must positively show GLM gone on both nodes
    stopped "$(unit_state here b12x-flare-production.service)" \
        && stopped "$(unit_state here b12x-flare@0.service)" \
        && stopped "$(unit_state peer_probe b12x-flare@1.service)" \
        && [[ $(procs here "$GLM_PROC") == none && $(procs peer_probe "$GLM_PROC") == none ]]
}

fence_glm() {  # returns non-zero on any failure; the caller restores
    systemctl --user stop b12x-flare-production-watchdog.timer b12x-flare-production-watchdog.service || return 1
    systemctl --user stop b12x-flare-tailscale.service || return 1
    systemctl --user stop b12x-flare-production.service || return 1
    local i
    for i in $(seq 60); do
        if glm_stopped; then
            stopped "$(unit_state here b12x-flare-production-watchdog.timer)" || return 1
            stopped "$(unit_state here b12x-flare-tailscale.service)" || return 1
            return 0
        fi
        sleep 5
    done
    return 1
}

cmd_fence() {
    local secs=${1:-$DEADLINE_S} label
    [[ $secs =~ ^[0-9]+$ ]] || die "fence takes a whole number of seconds"
    mkdir -p "$R/windows"
    lock_wait 60 || die "another controller command holds the lock"
    [[ ! -s $LABEL_FILE ]] || die "window $(cat "$LABEL_FILE") is still open; restore it first"
    label="lil-$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir "$R/windows/$label" || die "cannot create the window folder"
    peer_probe mkdir -p "$R/windows/$label" || die "cannot create the window folder on the worker"
    STATE="$R/windows/$label"; LABEL=$label
    if [[ $GLM_RETURN == 1 ]]; then  # only a GLM return compares invocations
        systemctl --user show b12x-flare-production.service -p InvocationID --value > "$STATE/glm-invocation-before"
        [[ -n $(tr -d '[:space:]' < "$STATE/glm-invocation-before") ]] || die "no GLM invocation id"
    fi
    systemctl --user stop dsv41-lil-deadline.timer 2>/dev/null || true
    systemd-run --user --collect --unit dsv41-lil-deadline --on-active="${secs}s" \
        --timer-property=AccuracySec=1s --timer-property=RemainAfterElapse=no \
        /bin/bash "$SELF" abort deadline "$label" || die "could not arm the dead-man timer"
    if ! { printf '%s\n' "$label" > "$LABEL_FILE.tmp" && mv "$LABEL_FILE.tmp" "$LABEL_FILE"; }; then
        systemctl --user stop dsv41-lil-deadline.timer || true
        die "could not publish the window label"
    fi
    log "fence $label: dead-man restore armed for ${secs}s"
    # From here on GLM is touched: every failure restores at once, still under this lock.
    if ! fence_glm; then
        log "fence failed; running the restore"
        restore_locked fence-failed
        exit 1
    fi
    if ! touch "$STATE/fenced"; then
        log "could not write the fenced marker; running the restore"
        restore_locked fence-marker-failed
        exit 1
    fi
    log "GLM stopped on both ranks; healers disarmed"
}

not_kept() { [[ ! -e $STATE/keeping && ! -e $STATE/kept ]] || die "window $LABEL is kept (candidate serving); refusing $1"; }

cmd_download() {
    local label
    need_window; label=$LABEL; not_kept download
    lock_wait 60 || die "another controller command holds the lock"
    bind_window "$label" || die "window $label closed while waiting for the lock"
    not_kept download
    [[ -e $STATE/fenced && ! -e $STATE/aborting ]] || die "not fenced, or the window is aborting"
    local rank where
    local args=(download "$REPO" --config "$R/config.toml" --revision "$REVISION"
                --tensor-parallel "$TENSOR_PARALLEL" --core-cache "$R/cores" --cache-dir "$R/hf"
                --publisher-keys "$R/lil-publisher.json" --trust-store "$R/trust.toml")
    # stdout (the cache entry folder Flare prints) and the exit code go to their own files,
    # published atomically: a collected transient unit cannot tell success from "never ran".
    for rank in 0 1; do
        if [[ $rank == 1 ]]; then where=peer_probe; else where=here; fi
        "$where" rm -f "$STATE/download-$rank.rc" "$STATE/download-$rank.dir"
        # shellcheck disable=SC2016  # expanded by the inner bash
        "$where" systemd-run --user --collect --unit "dsv41-lil-dl$rank" -p RuntimeMaxSec="$DOWNLOAD_TIMEOUT_S" \
            /bin/bash -c 'log=$1 dir=$2 rc=$3; shift 3; r=0; "$@" >"$dir.tmp" 2>>"$log" || r=$?; if [ "$r" = 0 ]; then mv "$dir.tmp" "$dir"; fi; echo "$r" > "$rc.tmp"; mv "$rc.tmp" "$rc"; exit "$r"' \
            _ "$STATE/download-$rank.log" "$STATE/download-$rank.dir" "$STATE/download-$rank.rc" \
            "$BIN" "${args[@]}" --rank "$rank" || die "could not start the rank $rank download"
    done
    log "downloads started (rank 0 here, rank 1 on the worker)"
}

download_result() {  # WHERE RANK -> running | <exit code> | lost | unknown
    local out
    # shellcheck disable=SC2016  # expanded by the inner bash
    out=$("$1" /bin/bash -c 'if systemctl --user is-active --quiet "$1"; then echo running; elif [ -s "$2" ]; then cat "$2"; else echo lost; fi' \
        _ "dsv41-lil-dl$2.service" "$STATE/download-$2.rc") \
        || out=unknown
    echo "${out:-unknown}"
}

cmd_wait_download() {
    need_window
    local deadline=$((SECONDS + DOWNLOAD_TIMEOUT_S + 120)) r0 r1 r unknown=0 head_gb worker_gb
    while (( SECONDS < deadline )); do
        r0=$(download_result here 0); r1=$(download_result peer_probe 1)
        head_gb=$(du -s -BG "$R/hf" "$R/cores" 2>/dev/null | awk '{s += $1 + 0} END {print s "G"}') || head_gb='?'
        worker_gb=$(peer du -s -BG "$R/hf" "$R/cores" 2>/dev/null | awk '{s += $1 + 0} END {print s "G"}') || worker_gb='?'
        log "download rank0=$r0 rank1=$r1 cache use (hf+cores) head=$head_gb worker=$worker_gb"
        if [[ $r0 == unknown || $r1 == unknown ]]; then
            (( ++unknown < 6 )) || die "download state unreadable 6 times in a row"
        else
            unknown=0
        fi
        for r in "$r0" "$r1"; do
            [[ $r == running || $r == unknown || $r == 0 ]] || die "download failed: rank0=$r0 rank1=$r1"
        done
        if [[ $r0 == 0 && $r1 == 0 ]]; then log "downloads complete"; return 0; fi
        sleep 30
    done
    die "download timeout"
}

core_of() {  # WHERE RANK -> the core file of the cache entry that rank's download printed
    local dir
    dir=$("$1" cat "$STATE/download-$2.dir") || die "rank $2 download folder not recorded"
    dir=$(tail -n 1 <<<"$dir")
    [[ $dir == "$R/cores/"* ]] || die "rank $2 download folder '$dir' is outside $R/cores"
    "$1" test -f "$dir/model.safetensors" || die "no model.safetensors in rank $2 entry $dir"
    printf '%s\n' "$dir/model.safetensors"
}

memory_ok() {  # node side: MemFree and MemAvailable in GiB against the start gate
    awk -v f="$START_MEMFREE_GIB" -v a="$START_MEMAVAIL_GIB" '
        /^MemFree:/ {free=$2/1048576} /^MemAvailable:/ {avail=$2/1048576}
        END {printf "free=%.1f avail=%.1f\n", free, avail; exit !(free>=f && avail>=a)}' /proc/meminfo
}

release_cache() {
    /usr/bin/python3 "$KIT/release_cache.py" "$R/cores" "$R/hf"
    peer_in /usr/bin/python3 - "$R/cores" "$R/hf" < "$KIT/release_cache.py"
}

watchdog_argv() {  # RANK -> memwatch argv for that node (one element per line)
    printf '%s\n' /usr/bin/python3 "$STATE/memwatch.py" --rank-unit "dsv41-lil-r$1.service" \
        --out "$STATE/memory-$1.jsonl" --kill-gib "$KILL_MEMAVAIL_GIB" --abort-gib "$ABORT_MEMAVAIL_GIB" \
        --samples "$ABORT_SAMPLES"
    if [[ $1 == 0 ]]; then
        printf '%s\n' --worker "$WORKER" --worker-log "$STATE/memory-1.jsonl" \
            --lost-s "$TELEMETRY_LOST_S" --window "$SELF" --label "$LABEL"
    fi
}

cmd_start() {
    local label
    need_window; label=$LABEL; not_kept start
    lock_wait 60 || die "another controller command holds the lock"
    bind_window "$label" || die "window $label closed while waiting for the lock"
    not_kept start
    [[ -e $STATE/fenced && ! -e $STATE/aborting ]] || die "not fenced, or the window is aborting"
    local core0 core1 out i ok=0 head="" worker=""
    core0=$(core_of here 0); core1=$(core_of peer_probe 1)
    printf '%s\n' "$core0" > "$STATE/core-path-0"; printf '%s\n' "$core1" > "$STATE/core-path-1"
    release_cache 2>&1 | tee -a "$STATE/controller.log"
    for i in $(seq 120); do
        if head=$(memory_ok) && worker=$(peer_fn memory_ok); then ok=1; break; fi
        sleep 5
    done
    log "memory gate head[$head] worker[$worker]"
    [[ $ok == 1 ]] || die "memory gate not met within 600 s"
    [[ ! -e $STATE/aborting ]] || die "window is aborting; ranks not started"
    local -a argv0 argv1 w0 w1 bind
    out=$(render 0 "$core0") || die "render rank 0"; mapfile -t argv0 <<<"$out"
    out=$(render 1 "$core1") || die "render rank 1"; mapfile -t argv1 <<<"$out"
    out=$(watchdog_argv 0); mapfile -t w0 <<<"$out"
    out=$(watchdog_argv 1); mapfile -t w1 <<<"$out"
    printf '%q ' "${argv0[@]}" > "$STATE/argv-0"; printf '%q ' "${argv1[@]}" > "$STATE/argv-1"
    install -m 0644 "$KIT/memwatch.py" "$STATE/memwatch.py"
    : > "$STATE/memory-0.jsonl"  # a fresh receipt per start, so an old line cannot pass the check below
    peer_probe truncate -s 0 "$STATE/memory-1.jsonl" || die "could not reset the worker watchdog receipt"
    # shellcheck disable=SC2016  # expanded by the inner bash
    peer_in /bin/bash -c 'cat > "$1.tmp" && mv "$1.tmp" "$1"' _ "$STATE/memwatch.py" < "$KIT/memwatch.py" \
        || die "could not copy the watchdog to the worker"
    peer_probe systemd-run --user --collect --unit dsv41-lil-memwatch1 -p RuntimeMaxSec="$RANK_MAX_S" \
        -p StandardOutput=append:"$STATE/memwatch-1.log" -p StandardError=append:"$STATE/memwatch-1.log" \
        "${w1[@]}" || die "worker watchdog did not start"
    systemd-run --user --collect --unit dsv41-lil-memwatch0 -p RuntimeMaxSec="$RANK_MAX_S" \
        -p StandardOutput=append:"$STATE/memwatch-0.log" -p StandardError=append:"$STATE/memwatch-0.log" \
        "${w0[@]}" || die "head watchdog did not start"
    ok=0
    for i in $(seq 30); do  # both watchdogs alive and the head sees fresh worker samples
        if [[ $(unit_state here dsv41-lil-memwatch0.service) == active ]] \
            && [[ $(unit_state peer_probe dsv41-lil-memwatch1.service) == active ]] \
            && grep -q '"worker_fresh": true.*"breach": null' <<<"$(tail -n 1 "$STATE/memory-0.jsonl" 2>/dev/null)"; then
            ok=1; break
        fi
        sleep 1
    done
    [[ $ok == 1 ]] || die "memory watchdogs not healthy on both nodes"
    bind=(-p RuntimeMaxSec="$RANK_MAX_S" -p After=dsv41-lil-memwatch1.service -p BindsTo=dsv41-lil-memwatch1.service)
    peer_probe systemd-run --user --collect --unit dsv41-lil-r1 "${bind[@]}" \
        -p StandardOutput=append:"$STATE/rank-1.log" -p StandardError=append:"$STATE/rank-1.log" \
        "${argv1[@]}" || die "rank 1 did not start"
    bind=(-p RuntimeMaxSec="$RANK_MAX_S" -p After=dsv41-lil-memwatch0.service -p BindsTo=dsv41-lil-memwatch0.service)
    systemd-run --user --collect --unit dsv41-lil-r0 "${bind[@]}" \
        -p StandardOutput=append:"$STATE/rank-0.log" -p StandardError=append:"$STATE/rank-0.log" \
        "${argv0[@]}" || die "rank 0 did not start"
    touch "$STATE/started"
    log "ranks started; cores $core0 | $core1"
}

rank_alive() {  # RANK -> 0 alive, 1 gone, 2 unknown
    local s
    if [[ $1 == 0 ]]; then s=$(unit_state here dsv41-lil-r0.service); else s=$(unit_state peer_probe dsv41-lil-r1.service); fi
    case $s in active|activating) return 0 ;; unknown) return 2 ;; *) return 1 ;; esac
}

cmd_wait_ready() {
    need_window
    local deadline=$((SECONDS + READY_TIMEOUT_S)) start=$SECONDS rank rc unknown=0 any_unknown
    while (( SECONDS < deadline )); do
        if curl -fsS -m 5 "http://127.0.0.1:$API_PORT/v1/models" > "$STATE/models.json" 2>/dev/null; then
            log "API ready $((SECONDS - start)) s after wait-ready began"
            return 0
        fi
        any_unknown=0
        for rank in 0 1; do
            rc=0; rank_alive "$rank" || rc=$?
            if [[ $rc == 1 ]]; then die "rank $rank exited (see rank-$rank.log on its node)"; fi
            if [[ $rc == 2 ]]; then any_unknown=1; fi
        done
        if (( any_unknown )); then
            (( ++unknown < 6 )) || die "rank state unreadable 6 times in a row"
        else
            unknown=0
        fi
        sleep 15
    done
    die "API not ready within $READY_TIMEOUT_S s"
}

cmd_identity() {
    need_window
    local p0 p1 core0 core1
    core0=$(cat "$STATE/core-path-0"); core1=$(cat "$STATE/core-path-1")
    p0=$(systemctl --user show dsv41-lil-r0.service -p MainPID --value)
    p1=$(peer_probe systemctl --user show dsv41-lil-r1.service -p MainPID --value)
    [[ $p0 -gt 0 && $p1 -gt 0 ]] || die "a rank is not running"
    {
        echo "rank0_exe_sha256=$(sha256sum "/proc/$p0/exe" | cut -d' ' -f1)"
        echo "rank1_exe_sha256=$(peer_probe sha256sum "/proc/$p1/exe" | cut -d' ' -f1)"
        echo "rank0_core=$core0 $(stat -c '%s bytes, mtime %y' "$core0")"
        echo "rank1_core=$core1 $(peer_probe stat -c '%s bytes, mtime %y' "$core1")"
        echo "rank0_argv=$(tr '\0' ' ' < "/proc/$p0/cmdline")"
        echo "rank1_argv=$(peer_probe cat "/proc/$p1/cmdline" | tr '\0' ' ')"
        echo "revision=$REVISION deployment=$DEPLOYMENT"
    } > "$STATE/identity.txt"
    grep -qx "rank0_exe_sha256=$FLARE_EXE_SHA256" "$STATE/identity.txt" || die "rank 0 runs another binary"
    grep -qx "rank1_exe_sha256=$FLARE_EXE_SHA256" "$STATE/identity.txt" || die "rank 1 runs another binary"
    [[ $(tr '\0' '\n' < "/proc/$p0/cmdline") == "$(render 0 "$core0")" ]] || die "rank 0 argv differs from render"
    [[ $(peer_probe cat "/proc/$p1/cmdline" | tr '\0' '\n') == "$(render 1 "$core1")" ]] || die "rank 1 argv differs from render"
    grep -q "\"$SERVED_NAME\"" "$STATE/models.json" || die "served name missing from /v1/models"
    log "identity recorded"
}

cmd_smoke() {
    need_window
    rm -f "$STATE/smoke-ok"
    /usr/bin/python3 "$KIT/smoke.py" --base "http://127.0.0.1:$API_PORT" --model "$SERVED_NAME" --out "$STATE/smoke.json"
    touch "$STATE/smoke-ok"
}

cmd_bench() {
    need_window
    /usr/bin/python3 "$KIT/bench.py" --base "http://127.0.0.1:$API_PORT" --tokenizer "$R/tokenizer.json" \
        --model "$SERVED_NAME" --slot-cap "$MAX_CONCURRENCY" --reps "$BENCH_REPS" \
        --decode-tokens "$BENCH_DECODE_TOKENS" --seed "$BENCH_SEED" \
        --out "$STATE/bench-$(date -u +%Y%m%dT%H%M%SZ).jsonl" "$@"
}

stop_candidate() {  # 0 only when the candidate is positively gone on both nodes
    systemctl --user stop dsv41-lil-r0.service 2>/dev/null || true
    peer_probe systemctl --user stop dsv41-lil-r1.service 2>/dev/null || true
    local i
    for i in $(seq 36); do
        [[ $(procs here "$CANDIDATE") == none && $(procs peer_probe "$CANDIDATE") == none ]] \
            && stopped "$(unit_state here dsv41-lil-r0.service)" \
            && stopped "$(unit_state peer_probe dsv41-lil-r1.service)" && return 0
        sleep 5
    done
    log "candidate not confirmed gone after 180 s; killing its processes"
    pkill -9 -u "$CLUSTER_USER" -f "$CANDIDATE" || true
    peer_probe pkill -9 -u "$CLUSTER_USER" -f "$CANDIDATE" || true
    systemctl --user stop dsv41-lil-r0.service 2>/dev/null || true
    peer_probe systemctl --user stop dsv41-lil-r1.service 2>/dev/null || true
    sleep 10
    [[ $(procs here "$CANDIDATE") == none && $(procs peer_probe "$CANDIDATE") == none ]] \
        && stopped "$(unit_state here dsv41-lil-r0.service)" \
        && stopped "$(unit_state peer_probe dsv41-lil-r1.service)"
}

cmd_stop() {
    local label
    need_window; label=$LABEL
    lock_wait 60 || die "another controller command holds the lock"
    bind_window "$label" || die "window $label closed while waiting for the lock"
    stop_candidate || die "candidate not confirmed gone on both nodes"
    log "candidate stopped on both nodes"
}

glm_start() {  # start GLM through its own unit and let its own restart policy run; no reset-failed
    systemctl --user start b12x-flare-production.service && return 0
    log "GLM start reported failure; following its own restart policy"
    local i s
    for i in $(seq 120); do
        s=$(unit_state here b12x-flare-production.service)
        [[ $s == active ]] && return 0
        [[ $s == failed || $s == inactive ]] && return 1  # no automatic restart pending
        sleep 30
    done
    return 1
}

restore_locked() {  # REASON; the caller holds the lock and has bound the window
    local reason=$1 problems=() after
    log "restore ($reason)"
    touch "$STATE/aborting" 2>/dev/null || true
    [[ -n ${DSV41_IN_WINDOW:-} ]] || systemctl --user stop dsv41-lil-window.service dsv41-lil-serve.service 2>/dev/null || true
    systemctl --user stop dsv41-lil-dl0.service 2>/dev/null || true
    peer_probe systemctl --user stop dsv41-lil-dl1.service 2>/dev/null || true
    if ! stop_candidate; then
        log "RESTORE INCOMPLETE: candidate not confirmed gone on both nodes; GLM NOT started"
        touch "$STATE/restore-incomplete"
        exit 1
    fi
    systemctl --user stop dsv41-lil-memwatch0.service 2>/dev/null || true
    peer_probe systemctl --user stop dsv41-lil-memwatch1.service 2>/dev/null || true
    release_cache >> "$STATE/controller.log" 2>&1 || log "file cache release failed (continuing)"
    if [[ $GLM_RETURN != 1 ]]; then  # owner decision: the cluster never loads GLM
        systemctl --user stop dsv41-lil-deadline.timer 2>/dev/null || true
        # Close only when the watchdogs and the timer are positively stopped on both nodes.
        stopped "$(unit_state here dsv41-lil-memwatch0.service)" || problems+=("head watchdog still active")
        stopped "$(unit_state peer_probe dsv41-lil-memwatch1.service)" || problems+=("worker watchdog not confirmed stopped")
        stopped "$(unit_state here dsv41-lil-deadline.timer)" || problems+=("dead-man timer still active")
        if (( ${#problems[@]} )); then
            log "RESTORE INCOMPLETE: candidate stopped, but ${problems[*]}; window left open"
            touch "$STATE/restore-incomplete"
            exit 1
        fi
        rm -f "$STATE/fenced" "$LABEL_FILE"
        touch "$STATE/stopped"
        [[ -n ${DSV41_IN_SUPERVISE:-} ]] || systemctl --user stop dsv41-lil-supervise.service 2>/dev/null || true
        log "candidate stopped on both nodes; GLM not started (GLM_RETURN=0); window $LABEL closed ($reason)"
        return 0
    fi
    if glm_start; then
        systemctl --user start b12x-flare-tailscale.service || problems+=("proxy did not start")
        systemctl --user start b12x-flare-production-watchdog.timer || problems+=("watchdog timer did not start")
        glm_healthy || problems+=("GLM /health is not ok")
    else
        problems+=("GLM owner did not start; proxy and watchdog left stopped")
    fi
    systemctl --user show b12x-flare-production.service -p InvocationID --value > "$STATE/glm-invocation-after"
    after=$(cat "$STATE/glm-invocation-after")
    [[ -n $after && $after != "$(cat "$STATE/glm-invocation-before")" ]] || problems+=("GLM invocation did not change")
    systemctl --user stop dsv41-lil-deadline.timer 2>/dev/null || true
    if (( ${#problems[@]} )); then
        log "RESTORE INCOMPLETE: ${problems[*]}"
        touch "$STATE/restore-incomplete"
        exit 1
    fi
    rm -f "$STATE/fenced" "$LABEL_FILE"
    touch "$STATE/restored"
    [[ -n ${DSV41_IN_SUPERVISE:-} ]] || systemctl --user stop dsv41-lil-supervise.service 2>/dev/null || true
    log "GLM T restored and healthy; healers re-armed; window $LABEL closed ($reason)"
}

cmd_restore() {  # REASON [LABEL]
    local reason=$1 label=${2:-}
    if bind_window "$label"; then
        label=$LABEL  # from here on, only this window (never one opened later)
        touch "$STATE/aborting" 2>/dev/null || true  # stops a queued start from launching ranks
    elif [[ -z $label ]]; then
        echo "no open window; nothing to restore ($reason)" >&2
        return 0
    fi
    mkdir -p "$R/windows"
    lock_wait 7200 || die "lock not acquired in 2 h; restore not attempted"
    if ! bind_window "$label"; then
        log "no open window named $label; nothing to restore ($reason)"
        return 0
    fi
    if [[ $reason == abort-* && -e $STATE/restore-incomplete ]]; then
        log "$reason: an earlier restore of $LABEL was incomplete; not retrying automatically (a person must look)"
        exit 1
    fi
    restore_locked "$reason"
}

cmd_window() {  # the whole window; launched with systemd-run so a dropped ssh session cannot cut it
    local step
    export DSV41_IN_WINDOW=1
    cmd_fence
    exec 9>&-
    for step in download wait-download start wait-ready identity smoke bench; do
        if ! /bin/bash "$SELF" "$step"; then
            /bin/bash "$SELF" abort "step-$step-failed" "$LABEL"
            exit 1
        fi
    done
    cmd_restore window-complete "$LABEL"
}

keep_blocked() {  # prints why keeping is not safe now; prints nothing when it is
    local u units
    if [[ -e $STATE/aborting ]]; then echo "the window is aborting"; return; fi
    for u in dsv41-lil-r0.service dsv41-lil-memwatch0.service dsv41-lil-supervise.service; do
        [[ $(unit_state here "$u") == active ]] || { echo "$u is not active"; return; }
    done
    for u in dsv41-lil-r1.service dsv41-lil-memwatch1.service; do
        [[ $(unit_state peer_probe "$u") == active ]] || { echo "worker $u is not active"; return; }
    done
    stopped "$(unit_state here dsv41-lil-deadline.service)" || { echo "the dead-man restore is running"; return; }
    units=$(systemctl --user list-units --plain --no-legend --state=active,activating 'dsv41-lil-abort-*') \
        || { echo "cannot list abort units"; return; }
    [[ -z $units ]] || { echo "an abort is queued"; return; }
    glm_stopped || { echo "GLM T is not confirmed stopped"; return; }
    candidate_healthy || echo "candidate /health is not ok"
}

candidate_status() {  # -> the /health JSON status, or "down" (transport or HTTP error) or "bad" (not that JSON)
    local out
    out=$(curl -fsS -m 10 "http://127.0.0.1:$API_PORT/health" 2>/dev/null) || { echo down; return; }
    /usr/bin/python3 -c 'import json, sys; print(json.loads(sys.argv[1])["status"])' "$out" 2>/dev/null || echo bad
}
candidate_healthy() { [[ $(candidate_status) == ok ]]; }

cmd_keep() {  # the candidate stays serving: disarm the dead-man timer; GLM stays stopped
    local why
    need_window
    lock_wait 60 || die "another controller command holds the lock"
    bind_window "$LABEL" || die "the window closed"
    [[ -e $STATE/started ]] || die "candidate not started"
    [[ $STATE/smoke-ok -nt $STATE/started ]] || die "no passing smoke for this start"
    # The health supervisor takes over from the dead-man timer, so it must be up first.
    if [[ $(unit_state here dsv41-lil-supervise.service) != active ]]; then
        systemd-run --user --collect --unit dsv41-lil-supervise -p Restart=on-failure -p RestartSec=10 \
            /bin/bash "$SELF" supervise "$LABEL" \
            || die "could not start the health supervisor"
        sleep 2
    fi
    why=$(keep_blocked); [[ -z $why ]] || die "not keeping: $why"
    touch "$STATE/keeping" || die "cannot write the keeping marker"
    systemctl --user stop dsv41-lil-deadline.timer || die "could not disarm the dead-man timer"
    stopped "$(unit_state here dsv41-lil-deadline.timer)" || die "dead-man timer still active"
    # Re-check: a breach or the deadline may have fired while the timer was being stopped.
    why=$(keep_blocked)
    [[ -z $why ]] || die "dead-man timer disarmed but not keeping: $why (the supervisor stops the candidate)"
    touch "$STATE/kept"
    log "window $LABEL kept: candidate stays serving, GLM stays stopped, dead-man timer replaced by the health supervisor; 'window.sh restore' stops it"
}

worker_unit_state() {  # UNIT -> ActiveState on the worker, bounded in time; "unknown" on any failure
    local out
    out=$(timeout 25 "${SSH_IN[@]}" -n "$WORKER" "systemctl --user show $1 -p ActiveState --value" 2>/dev/null) \
        && [[ -n $out ]] || out=unknown
    echo "$out"
}

cmd_supervise() {  # LABEL; once keeping starts, restores GLM T when the candidate is down
    local label=${1:-} cur rank_fails=0 health_fails=0 keep_fails=0 orphan_fails=0 s age h why
    [[ $label =~ ^lil-[0-9]{8}T[0-9]{6}Z$ ]] || die "supervise needs the window label"
    LABEL=$label; STATE="$R/windows/$label"
    export DSV41_IN_SUPERVISE=1  # restore then leaves this unit to exit by itself
    log "health supervisor up for $label (acts once the window is being kept)"
    while :; do
        # Only a confirmed close (label gone or replaced) ends supervision; a failed read is retried.
        [[ -e $LABEL_FILE ]] || break
        if ! cur=$(cat "$LABEL_FILE" 2>/dev/null); then sleep "$SUPERVISE_EVERY_S"; continue; fi
        [[ $cur == "$label" ]] || break
        why=""
        if [[ -e $STATE/aborting ]]; then
            # A restore owns the window. If nobody holds the lock for 3 checks and no restore failed
            # on record, that restore died part-way: run one. A recorded failure waits for a person.
            if [[ ! -e $STATE/restore-incomplete ]] && lock_free; then
                orphan_fails=$((orphan_fails + 1))
            else
                orphan_fails=0
            fi
            (( orphan_fails < 3 )) || why="a restore stopped part-way (aborting marker, lock free)"
        elif [[ -e $STATE/keeping || -e $STATE/kept ]]; then
            orphan_fails=0
            # Local checks first, so a hung worker probe cannot hide them.
            age=$(( $(date +%s) - $(stat -c %Y "$STATE/memory-0.jsonl" 2>/dev/null || echo 0) ))
            h=$(candidate_status)
            s="$(unit_state here dsv41-lil-r0.service) $(worker_unit_state dsv41-lil-r1.service)"
            # A keep that died after disarming the timer: no serve unit and nobody holding the lock.
            if [[ ! -e $STATE/kept ]] && ! systemctl --user is-active --quiet dsv41-lil-serve.service && lock_free; then
                keep_fails=$((keep_fails + 1))
            else
                keep_fails=0
            fi
            if [[ $s =~ inactive|failed ]] || (( age > 30 || age < -60 )); then
                rank_fails=$((rank_fails + 1))
            elif [[ $s == "active active" ]]; then
                rank_fails=0
            fi
            if [[ $h == ok || $h == sleeping ]]; then
                health_fails=0
            else
                health_fails=$((health_fails + 1))
                log "supervisor: /health $h ($health_fails of $SUPERVISE_HEALTH_FAILS)"
            fi
            (( keep_fails < 2 )) || why="keep interrupted after the dead-man timer was disarmed"
            (( rank_fails < SUPERVISE_RANK_FAILS )) || why="rank or watchdog down (ranks: $s, receipt age ${age}s)"
            (( health_fails < SUPERVISE_HEALTH_FAILS )) || why="/health failing for $health_fails checks"
        fi
        if [[ -n $why ]]; then
            log "SUPERVISE: candidate down ($why); stopping it$( [[ $GLM_RETURN == 1 ]] && echo " and restoring GLM T")"
            /bin/bash "$SELF" abort "candidate-down" "$label" || log "SUPERVISE: restore did not complete; a person must look"
            exit 0  # never loop on a failed restore
        fi
        sleep "$SUPERVISE_EVERY_S"
    done
    log "health supervisor: window $label is closed; exiting"
}

cmd_serve() {  # the rest of a fenced, downloading window, ending in keep instead of restore
    local step steps=(wait-download start wait-ready identity smoke keep)
    export DSV41_IN_WINDOW=1
    if ! bind_window; then  # no open window: this controller owns the fence and the downloads too
        cmd_fence
        exec 9>&-
        steps=(download "${steps[@]}")
    fi
    need_window
    [[ -e $STATE/fenced ]] || die "not fenced"
    [[ ! -e $STATE/keeping && ! -e $STATE/kept ]] || die "window $LABEL is already kept; run 'window.sh bench' to measure again"
    for step in "${steps[@]}"; do
        if ! /bin/bash "$SELF" "$step"; then
            /bin/bash "$SELF" abort "step-$step-failed" "$LABEL"
            exit 1
        fi
    done
    /bin/bash "$SELF" bench || { log "bench failed; candidate left serving (see the bench receipt)"; exit 1; }
    log "serve complete: candidate serving, bench receipt written"
}

case "${1:-}" in
    install) cmd_install ;;
    preflight) cmd_preflight ;;
    window) cmd_window ;;
    serve) cmd_serve ;;
    keep) cmd_keep ;;
    supervise) cmd_supervise "${2:-}" ;;
    fence) cmd_fence "${2:-}" ;;
    download) cmd_download ;;
    wait-download) cmd_wait_download ;;
    start) cmd_start ;;
    wait-ready) cmd_wait_ready ;;
    identity) cmd_identity ;;
    smoke) cmd_smoke ;;
    bench) shift; cmd_bench "$@" ;;
    stop) cmd_stop ;;
    restore) cmd_restore manual ;;
    abort) log "ABORT: ${2:-unspecified}"; cmd_restore "abort-${2:-unspecified}" "${3:-}" ;;
    render) shift; render "$@" ;;
    *) echo "usage: window.sh {install|preflight|window|serve|keep|supervise LABEL|fence [SECS]|download|wait-download|start|wait-ready|identity|smoke|bench|stop|restore|abort REASON [LABEL]|render RANK CORE}" >&2; exit 2 ;;
esac
