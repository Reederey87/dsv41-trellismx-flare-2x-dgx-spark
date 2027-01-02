#!/usr/bin/env bash
# Window controller for the DeepSeek-V4.1-Flash-1214 GB10 core (WARMIND since 2026-12-31; LIL 2.65 bpw before) on Flare (2x DGX Spark, TP2; engine pinned in window.conf).
# Runs on the head (spark1) as nvidia, from a staged copy of the kit (never from a checkout).
#
# Commands:
#   install        both nodes: the pinned Flare release binary, publisher profile, config (no downtime)
#   preflight      read-only checks on both nodes (no downtime)
#   serve [--auto] (unit dsv41-lil-serve) fence and download when no window is open, then
#                  wait-download, start, wait-ready, identity, smoke, keep, bench. The candidate stays serving.
#                  A failed step before keep aborts (which stops the candidate); a failed
#                  bench after keep is only logged, so a working server is not torn down. --auto (the
#                  production watchdog) resolves the core offline from the local cache and skips the bench
#   arm | disarm   production: install and enable the dsv41-watchdog timer (pinned to this staged kit),
#                  or disable it and wait for a running check to finish; serving is left as it is
#   watchdog       (unit dsv41-watchdog, from the timer) close a window left stale by a reboot or a dead
#                  supervisor, then start `serve --auto` when no window is open, within the start budget; on a
#                  kept window it brings the client gate in line with its rule (it may close or open it)
#   units          print the watchdog timer and service unit files that arm installs
#   experiment begin [DURATION] | end | adopt | status   the recovery transaction around every experiment:
#                  begin registers a persistent deadline (and a boot-time run) that restores the
#                  known-good arm, then disarms production and stops serving; end restores the
#                  known-good arm now; adopt (owner go) arms the serving candidate instead
#   recover        (unit dsv41-recovery, known-good kit only) stop the candidate, restore the known-good
#                  config, arm and start the known-good kit, verify it serves, then end the experiment
#   close REASON LABEL  (watchdog only, in a dsv41-lil-abort-watchdog-* unit) the safe restore of LABEL
#   ingress open|close|status  the client gate (127.0.0.1:INGRESS_PORT -> API_PORT): open only for the kept,
#                  healthy known-good arm outside an experiment and a bench; closed by every fence, restore,
#                  experiment begin and night, and bound to rank 0's unit (stopping that rank stops the gate)
#   store [check FILE]  the shared store's manifest (trust.toml, config.toml, publisher, cores/ listing) on
#                  both nodes, or compare it with an earlier one (TODO M-6); exit 1 on any difference
#   probe          with serving stopped: resolve both ranks' cores offline with this kit's binary and show
#                  that the shared store did not change (TODO M-6)
#   attention [ack]  print the lines a person must read (every ATTENTION and "a person must look"), or
#                  acknowledge them (moved to attention.acked); bin/morning.sh shows them
#   prune DAYS     closed windows older than DAYS (7 or more) on both nodes: receipts kept, logs removed
#   night | resume  planned stop: no automatic start until the next boot, gate closed, serving stopped;
#                  resume undoes it without a reboot
#   inspect OUTDIR CORE0 CORE1  flare inspect --all --json of each rank's own core, under the window lock,
#                  only with no window open and no flare process (after experiment begin or night);
#                  both files appear together in a new OUTDIR/inspect-<UTC time>/ folder (one rename)
#   keep           start the health supervisor, disarm the dead-man timer, mark the window kept
#   supervise LABEL  (unit dsv41-lil-supervise) after keep, stop the candidate when a rank, the head
#                  watchdog or /health stays down; exits when the window closes
#   sessions       the session bench (sessions.py): warm turns, a filled cache, a cold prompt next to a live stream
#   metrics [TAG]  save the server's /metrics of the open window now (the supervisor does it on its own)
#   fence [SECS]   open a window: node checks, the dead-man restore armed, the window label published
#   download | wait-download | start | wait-ready | identity | smoke | bench   single steps
#   stop           stop both candidate ranks and confirm their processes are gone on both nodes
#   restore        stop the candidate on both nodes and close the window
#   abort REASON [LABEL]  record REASON, then restore; LABEL binds the abort to one window
#   render RANK CORE      print the serving argv for a rank (used by start, identity and tests)
#
# Safety model: two locks. The window lock (windows/.lock) serialises every window change and is held
# through the whole fence and restore. The production lock (production/.lock) serialises begin, adopt,
# recover, arm, disarm, night and resume; a holder takes the window lock only briefly, after it (never the reverse).
# A restore closes the window only when the candidate is confirmed gone on both nodes. Each
# rank is bound (BindsTo) to its own node's memory watchdog and capped at RANK_MAX_S, so it
# cannot outlive the watchdog. With production armed, the dsv41-watchdog timer runs after a reboot:
# it waits for the worker, closes the window the reboot left behind, and starts the recipe again.
set -euo pipefail
KIT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SELF="$KIT/window.sh"
set -a
# shellcheck source-path=SCRIPTDIR source=window.conf
source "$KIT/window.conf"
set +a
LABEL_FILE="$R/windows/current"
KG="$R/production/known-good"   # the launch manifest `arm` records; recovery restores this arm
EXP="$R/production/experiment"  # present while an experiment is open
INHIBIT="/run/user/$(id -u)/dsv41-no-auto-start"  # set by `night`; tmpfs, so it ends with the boot
ATTN="$R/production/attention"  # lines a person must read (TODO P0-6); `window.sh attention` shows them
SSH_IN=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
CANDIDATE="$R/bin/.*/flare run"
STATE=""
LABEL=""

log() {  # best effort: a full disk must never stop an abort
    local line
    line="[$(date -u +%FT%TZ)] $*"
    printf '%s\n' "$line" >&2 || true
    if [[ -n $STATE && -d $STATE ]]; then printf '%s\n' "$line" >> "$STATE/controller.log" 2>/dev/null || true; fi
    attention_note "$*"
}
attention_note() {  # TEXT: kept for a person when it asks for one; best effort, a repeat of the last line is skipped
    [[ $1 == *ATTENTION* || $1 == *"a person must look"* ]] || return 0
    # Under a short lock that `attention ack` also takes, so no line lands between its copy and its emptying,
    # and the repeat check reads what ack left.
    ( mkdir -p "${ATTN%/*}" && exec 4>>"$ATTN.lock" && flock -w 2 4 || exit 0
      last=""
      if [[ -s $ATTN ]]; then last=$(tail -n 1 "$ATTN" | sed 's/^\[[^]]*\] //') || last=""; fi
      [[ $last == "$1" ]] || printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$1" >> "$ATTN" ) 2>/dev/null || true
}
die() { log "FAIL: $*"; exit 1; }
refuse() { log "REFUSED: $*"; exit 3; }  # a start refused before it touched anything
here() { "$@"; }
peer() { "${SSH_IN[@]}" -n "$WORKER" "$(printf '%q ' "$@")"; }
peer_in() { "${SSH_IN[@]}" "$WORKER" "$(printf '%q ' "$@")"; }  # forwards stdin
peer_timeout() { local s=$1; shift; timeout "$s" "${SSH_IN[@]}" -n "$WORKER" "$(printf '%q ' "$@")"; }  # SECS CMD...
peer_probe() {  # peer, retried on ssh transport failure (255) only
    local rc
    for _ in 1 2 3; do
        rc=0; peer "$@" || rc=$?
        [[ $rc == 255 ]] || return "$rc"
        sleep 5
    done
    return 255
}
fn_script() {  # FUNC -> a script that runs that function with window.conf loaded and pipefail on
    printf 'set -a\n'; cat "$KIT/window.conf"; printf 'set +a\nset -o pipefail\n'; declare -f config_text "$1"; echo "$1"
}
config_text() { printf '[paths]\nhub_cache = "%s"\ncore_cache = "%s"\n' "$R/hf" "$R/cores"; }  # the config install writes
peer_fn() { fn_script "$1" | "${SSH_IN[@]}" "$WORKER" bash -s; }  # FUNC on the worker
local_fn() { fn_script "$1" | /bin/bash -s; }  # FUNC here, in a fresh bash: never under a caller's || or &&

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
        --core-cache "$R/cores" --publisher-keys "$R/$PUBLISHER_FILE" --trust-store "$R/trust.toml" \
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
    if ! echo "$PUBLISHER_JSON_SHA256  $R/$PUBLISHER_FILE" | sha256sum -c --quiet - 2>/dev/null; then
        curl -fsSL --retry 3 -o "$R/.publisher.tmp" \
            "https://huggingface.co/$REPO/resolve/$REVISION/publisher.json"
        echo "$PUBLISHER_JSON_SHA256  $R/.publisher.tmp" | sha256sum -c --quiet -
        mv "$R/.publisher.tmp" "$R/$PUBLISHER_FILE"
    fi
    echo "$PUBLISHER_JSON_SHA256  $R/$PUBLISHER_FILE" | sha256sum -c --quiet -
    config_text > "$R/.config.tmp"
    mv "$R/.config.tmp" "$R/config.toml"
    printf '%s ok\n' "$(hostname)"
}

install_allowed() {  # 0 when this kit may write the shared runtime tree now (TODO M-6); unknown refuses
    local unit="$HOME/.config/systemd/user/dsv41-watchdog.service" kit enabled
    [[ -e $EXP ]] && return 0
    [[ -e $unit ]] || return 0  # a fresh cluster: no production watchdog installed yet
    kit=$(watchdog_unit_kit) || return 1
    [[ -n $kit ]] || return 1
    [[ $kit == "$KIT" ]] && return 0
    # Another kit's production: only when it is positively disarmed, not merely stopped for the night.
    enabled=$(systemctl --user is-enabled dsv41-watchdog.timer 2>/dev/null) || true
    [[ $enabled == disabled ]] && stopped "$(unit_state here dsv41-watchdog.timer)"
}

cmd_install() {
    mkdir -p "$R/windows"
    tx_lock 60 || die "the production lock is busy"  # lock order: production, then window
    lock_wait 60 || die "another controller command holds the lock"
    # The runtime tree (config.toml, trust.toml, cores/) is shared by every kit: outside an experiment only the
    # production kit installs, so another kit cannot change what the next automatic start runs (TODO M-6).
    install_allowed || die "production belongs to $(watchdog_unit_kit || echo 'an unreadable unit'): install another kit only inside an experiment (window.sh experiment begin), or after window.sh disarm"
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
    v=$(df -B1 --output=avail "$R" | tail -1 | tr -dc 0-9) && [[ -n $v ]] && v=$((v >> 30)) || v=ERR  # rounded down
    echo "disk_free_gb=${v:-ERR}"
    v=$(du -s -BG "$R/cores" "$R/hf" | awk '{s += $1 + 0} END {print s + 0}') || v=ERR; echo "cores_gb=${v:-ERR}"
    v=$(sha256sum "$R/$PUBLISHER_FILE" | cut -d' ' -f1) || v=ERR; echo "publisher=${v:-ERR}"
    v=$(sha256sum "$R/config.toml" | cut -d' ' -f1) || v=ERR; echo "config=${v:-ERR}"
    rc=0; pgrep -u "$CLUSTER_USER" -f "$R/bin/.*/flare (run|download)" >/dev/null || rc=$?
    case $rc in 0) echo stray=1 ;; 1) echo stray=0 ;; *) echo stray=ERR ;; esac
    if v=$(systemctl --user list-units --all --plain --no-legend 'dsv41-lil-*'); then
        echo "units=$(grep -c . <<<"$v" || true)"
    else
        echo units=ERR
    fi
}

facts_problem() {  # HEAD_FACTS WORKER_FACTS [units] -> prints the first problem, nothing when both nodes pass
    local head=$1 worker=$2 units=${3:-} k side free used
    for side in "$head" "$worker"; do
        if grep -q '=ERR$' <<<"$side"; then echo "a probe failed: $(grep '=ERR$' <<<"$side" | paste -sd' ')"; return; fi
        grep -qx "bin=$FLARE_EXE_SHA256" <<<"$side" || { echo "flare executable digest"; return; }
        grep -qx "publisher=$PUBLISHER_JSON_SHA256" <<<"$side" || { echo "publisher profile digest"; return; }
        grep -qx "min_free_kbytes=$MIN_FREE_KBYTES" <<<"$side" || { echo "vm.min_free_kbytes is not $MIN_FREE_KBYTES (MEMORY_LIMIT assumes it; see window.conf)"; return; }
        free=$(sed -n 's/^disk_free_gb=//p' <<<"$side"); used=$(sed -n 's/^cores_gb=//p' <<<"$side")
        [[ $free =~ ^[0-9]+$ && $used =~ ^[0-9]+$ ]] || { echo "disk probe unreadable"; return; }
        (( free + used >= DISK_NEED_GB )) || { echo "disk: ${free}G free + ${used}G downloaded < ${DISK_NEED_GB}G"; return; }
        # Logs and receipts need room too: a full disk would stall the watchdog receipts and abort the window.
        (( free >= MIN_DISK_FREE_GB )) || { echo "disk: only ${free}G free (logs and receipts need ${MIN_DISK_FREE_GB}G)"; return; }
        grep -qx 'stray=0' <<<"$side" || { echo "a candidate flare process is already running"; return; }
        if [[ -n $units ]]; then grep -qx 'units=0' <<<"$side" || { echo "a dsv41-lil unit is still loaded"; return; }; fi
    done
    for k in kernel driver config; do
        [[ $(grep "^$k=" <<<"$head") == "$(grep "^$k=" <<<"$worker")" ]] || { echo "nodes differ on $k"; return; }
    done
    # Not only equal on both nodes: the config this kit writes (TODO M-6).
    grep -qx "config=$(config_text | sha256sum | cut -d' ' -f1)" <<<"$head" \
        || { echo "config.toml is not the one this kit installs (window.sh install)"; return; }
}

cmd_preflight() {
    local head worker why
    head=$(node_facts)
    worker=$(peer_fn node_facts) || die "worker facts unavailable"
    printf 'head:\n%s\nworker:\n%s\n' "$head" "$worker"
    why=$(facts_problem "$head" "$worker" units)
    [[ -z $why ]] || die "$why"
    [[ ! -s $LABEL_FILE ]] || die "window $(cat "$LABEL_FILE") is open or stale; run restore first"
    [[ $(sha256sum "$R/tokenizer.json" | cut -d' ' -f1) == "$TOKENIZER_SHA256" ]] || die "tokenizer digest"
    "$BIN" --version
    log "preflight ok"
}

cmd_fence() {
    local secs=${1:-$DEADLINE_S} label why
    [[ $secs =~ ^[0-9]+$ ]] || die "fence takes a whole number of seconds"
    mkdir -p "$R/windows" || die "cannot create $R/windows"
    lock_wait 60 || refuse "another controller command holds the lock"
    [[ ! -s $LABEL_FILE ]] || refuse "window $(cat "$LABEL_FILE") is still open; restore it first"
    if [[ -n ${DSV41_AUTO:-} ]]; then  # an automatic start: production armed with this kit, checked under the lock
        [[ $(armed_kit) == "$KIT" ]] || refuse "production is not armed with this kit; automatic start cancelled"
        [[ ! -e $EXP || $(kg_get kit) == "$KIT" ]] || refuse "an experiment is open and $KIT is not the known-good kit; automatic start cancelled"
    elif [[ -e $R/production/recovering ]]; then
        refuse "a recovery of the known-good arm is in progress (window.sh experiment status)"
    fi
    [[ ! -e $INHIBIT ]] || refuse "starts are off for this boot (window.sh night); 'window.sh resume' first"
    # Nothing starts behind an open gate: it opens again only for a kept known-good window (ingress_sync).
    ingress_close || refuse "the client gate did not close"
    # Node facts (kernel reserve, digests, disk, strays) on every start, manual serve included (TODO P1-9b).
    why=$(start_facts); [[ -z $why ]] || die "not fencing: $why"
    label="lil-$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir "$R/windows/$label" || die "cannot create the window folder"
    peer_probe mkdir -p "$R/windows/$label" || die "cannot create the window folder on the worker"
    STATE="$R/windows/$label"; LABEL=$label
    cp /proc/sys/kernel/random/boot_id "$STATE/boot-id" || die "cannot record the boot id"
    printf '%s\n' "$KIT" > "$STATE/kit" || die "cannot record the kit"
    # An automatic window records the watchdog reservation it was launched with (empty for a recovery start),
    # so only that reservation can be refunded (refund_start).
    if [[ -n ${DSV41_AUTO:-} ]]; then
        [[ ${DSV41_START:-} =~ ^[0-9]*$ ]] || die "DSV41_START is not a start record"
        printf '%s\n' "${DSV41_START:-}" > "$STATE/auto" || die "cannot mark the window automatic"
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
    if ! touch "$STATE/fenced"; then  # from here on every failure restores at once, still under this lock
        log "could not write the fenced marker; running the restore"
        restore_locked fence-marker-failed
        exit 1
    fi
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
                --publisher-keys "$R/$PUBLISHER_FILE" --trust-store "$R/trust.toml")
    # stdout (the cache entry folder Flare prints) and the exit code go to their own files,
    # published atomically: a collected transient unit cannot tell success from "never ran".
    # Every start resolves the prepared local core offline, manual ones too (TODO M-6): a candidate binary must
    # never download into the shared store. DSV41_ONLINE=1 (exactly) allows the first download of a new revision.
    [[ ${DSV41_ONLINE:-} == 1 && -z ${DSV41_AUTO:-} ]] || args+=(--offline)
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
        --samples "$ABORT_SAMPLES" --arm-file "$STATE/rate-armed" --rate-mode "$RATE_MODE" \
        --rate-floor-gib "$RATE_FLOOR_GIB" --rate-horizon-s "$RATE_HORIZON_S" --max-bytes "$((MEMWATCH_MAX_MB << 20))"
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
    [[ $(cat "$STATE/kit" 2>/dev/null) == "$KIT" ]] || die "window $LABEL was opened by another kit; start it from that kit"
    local core0 core1 out ok=0 head="" worker=""
    core0=$(core_of here 0); core1=$(core_of peer_probe 1)
    printf '%s\n' "$core0" > "$STATE/core-path-0"; printf '%s\n' "$core1" > "$STATE/core-path-1"
    release_cache 2>&1 | tee -a "$STATE/controller.log"
    for _ in $(seq 120); do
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
    rm -f "$STATE/rate-armed"; peer_probe rm -f "$STATE/rate-armed" || die "could not reset the worker rate-rule arm file"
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
    for _ in $(seq 30); do  # both watchdogs alive and the head sees fresh worker samples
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
        if curl -fsS -m 5 "http://127.0.0.1:$API_PORT/v1/models" > "$STATE/models.json" 2>/dev/null \
            && [[ $(candidate_status) =~ ^(ok|sleeping)$ ]]; then
            log "API ready $((SECONDS - start)) s after wait-ready began"
            # Past the startup ramp: the memory watchdogs' fall-rate rule counts from here.
            { touch "$STATE/rate-armed" && peer_probe touch "$STATE/rate-armed"; } || die "could not arm the fall-rate rule"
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

start_lines() {  # LOG: what the start decided (cache plan and size, RoCE rails, prefix store), without the progress lines
    grep -E '^\[ +OK +\] (Plan cache|Allocate cache|Connect RoCE transport|Join host prefix stores)\.' "$1"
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
        # Kept here because the rank logs are capped and pruned (TODO P0-9).
        start_lines "$STATE/rank-0.log" | sed 's/^/rank0_start=/' || true
        peer_probe cat "$STATE/rank-1.log" | start_lines /dev/stdin | sed 's/^/rank1_start=/' || true
    } > "$STATE/identity.txt"
    grep -qx "rank0_exe_sha256=$FLARE_EXE_SHA256" "$STATE/identity.txt" || die "rank 0 runs another binary"
    grep -qx "rank1_exe_sha256=$FLARE_EXE_SHA256" "$STATE/identity.txt" || die "rank 1 runs another binary"
    [[ $(tr '\0' '\n' < "/proc/$p0/cmdline") == "$(render 0 "$core0")" ]] || die "rank 0 argv differs from render"
    [[ $(peer_probe cat "/proc/$p1/cmdline" | tr '\0' '\n') == "$(render 1 "$core1")" ]] || die "rank 1 argv differs from render"
    grep -q "\"$SERVED_NAME\"" "$STATE/models.json" || die "served name missing from /v1/models"
    log "identity recorded"
}

cmd_smoke() {  # [--dsml-trials N]: only that option passes through, so the target and receipt stay fixed
    local extra=()
    case $# in
        0) ;;
        2) [[ $1 == --dsml-trials && $2 =~ ^[1-9][0-9]*$ ]] || die "smoke takes nothing or --dsml-trials N (N >= 1)"
           extra=("$1" "$2") ;;
        *) die "smoke takes nothing or --dsml-trials N (N >= 1)" ;;
    esac
    need_window
    rm -f "$STATE/smoke-ok"
    /usr/bin/python3 "$KIT/smoke.py" --base "http://127.0.0.1:$API_PORT" --model "$SERVED_NAME" --out "$STATE/smoke.json" \
        ${extra[@]+"${extra[@]}"}
    touch "$STATE/smoke-ok"
}

cmd_bench() {  # [--sampler deepseek|glm|both] [--warmup basic|full]; receipts carry no client traffic
    local out extra=()
    while (( $# )); do  # only these pass through: target, output, matrix and window label stay the kit's
        case $1 in
            --sampler) [[ ${2:-} =~ ^(deepseek|glm|both)$ ]] || die "bench --sampler takes deepseek, glm or both" ;;
            --warmup) [[ ${2:-} =~ ^(basic|full)$ ]] || die "bench --warmup takes basic or full" ;;
            *) die "bench takes only --sampler deepseek|glm|both and --warmup basic|full" ;;
        esac
        extra+=("$1" "$2"); shift 2
    done
    need_window
    out="$STATE/bench-$(date -u +%Y%m%dT%H%M%SZ).jsonl"
    run_bench "$out" "$KIT/bench.py" --tokenizer "$R/tokenizer.json" --slot-cap "$MAX_CONCURRENCY" \
        --reps "$BENCH_REPS" --decode-tokens "$BENCH_DECODE_TOKENS" --seed "$BENCH_SEED" \
        --wide-concurrency "${BENCH_WIDE:-}" ${extra[@]+"${extra[@]}"}
}

cmd_sessions() {  # the session bench (TODO P0-8): about 25 minutes; it fills the prefix cache
    (( $# == 0 )) || die "sessions takes no argument"
    need_window
    run_bench "$STATE/sessions-$(date -u +%Y%m%dT%H%M%SZ).jsonl" "$KIT/sessions.py" --seed "$BENCH_SEED"
}

run_bench() {  # OUT SCRIPT ARGS...: SCRIPT with the arguments every bench takes, while the client gate stays closed
    local out=$1 script=$2 label=$LABEL pid rc=0; shift 2
    # Admission under the window lock: refuse an open gate before anything is published, then hold the
    # window's bench lock (fd 6) for the bench's lifetime. The bench inherits fd 6, so the gate stays
    # closed while it runs even if this shell dies; a second bench of the same window is refused.
    { lock_wait 60 && bind_window "$label"; } || die "could not bind window $label"
    if gate_listening; then
        exec 9>&-
        die "the client gate is open; benchmark inside an experiment (window.sh experiment begin) so the receipt has no client requests"
    fi
    { exec 6>"$STATE/.bench.lock" && flock -n 6; } 2>/dev/null || { exec 9>&-; die "another bench of window $label runs"; }
    exec 9>&-
    pid=$(systemctl --user show dsv41-lil-r0.service -p MainPID --value) || pid=0  # names the server start
    # The two scrapes mark the bench, so its requests can be taken out of the traffic record (TODO P0-9).
    save_metrics bench-begin || die "no metrics at the start of the bench: it could not be taken out of the traffic record"
    /usr/bin/python3 "$script" --base "http://127.0.0.1:$API_PORT" --model "$SERVED_NAME" --worker "$WORKER" \
        --window "$label" --server-pid "${pid:-0}" --out "$out" "$@" || rc=$?
    save_metrics bench-end || log "no metrics at the end of the bench"
    (( rc == 0 )) || die "bench failed (rc $rc)"
    ! gate_listening || die "the client gate is open after the bench; $out may hold client requests"
    bind_window "$label" || die "window $label closed during the bench; $out is not a receipt of a stable window"
    log "bench: client gate closed throughout ($out)"
    exec 6>&-  # the gate may open again from here
}

save_metrics() {  # [TAG]: the server's counters, which a stop would lose (TODO P0-9); never a health signal
    # metrics-last.prom is the newest complete scrape. A compressed copy goes to metrics/ every METRICS_KEEP_S,
    # and at once with a TAG (bench-begin, bench-end, stop). Bounded in time, and every failure is harmless.
    # One scrape at a time (fd 5): the numbers of two cannot be swapped, and an older one never lands on a newer one.
    # The supervisor's own scrape skips its turn rather than wait.
    local tag=${1:-} last now rc=0 tmp="$STATE/.metrics.$$"
    { exec 5>"$STATE/.metrics-lock"; } 2>/dev/null || return 1
    if [[ -n $tag ]]; then flock -w 3 5 || rc=1; else flock -n 5 || rc=1; fi
    (( rc == 0 )) || { exec 5>&-; return 1; }
    now=$(date +%s)
    last=$(stat -c %Y "$STATE/metrics/.last" 2>/dev/null) || last=0
    curl -fsS -m "$METRICS_TIMEOUT_S" "http://127.0.0.1:$API_PORT/metrics" > "$tmp" 2>/dev/null || rc=1
    if (( rc == 0 )) && { [[ -n $tag ]] || (( now - last >= METRICS_KEEP_S )); }; then
        { mkdir -p "$STATE/metrics" && gzip -c "$tmp" > "$tmp.gz" \
            && mv "$tmp.gz" "$STATE/metrics/$(date -u +%Y%m%dT%H%M%SZ)${tag:+-$tag}.prom.gz" \
            && touch "$STATE/metrics/.last"; } || rc=1
    fi
    if (( rc == 0 )); then mv "$tmp" "$STATE/metrics-last.prom" || rc=1; fi
    rm -f "$tmp" "$tmp.gz"
    exec 5>&-
    return "$rc"
}

cmd_metrics() {  # [TAG]
    (( $# <= 1 )) || die "metrics takes one tag"
    [[ ${1:-} =~ ^[a-z0-9]*$ ]] || die "metrics takes a tag of letters and digits"
    need_window
    save_metrics "${1:-manual}" || die "no metrics saved (is the server up?)"
}

stop_candidate() {  # 0 only when the candidate is positively gone on both nodes
    systemctl --user stop dsv41-lil-r0.service 2>/dev/null || true
    peer_probe systemctl --user stop dsv41-lil-r1.service 2>/dev/null || true
    for _ in $(seq 36); do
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
    save_metrics stop || log "no last metrics before the stop"
    stop_candidate || die "candidate not confirmed gone on both nodes"
    log "candidate stopped on both nodes"
}

experiment_failed() {  # REASON: during an experiment, a failure-driven close starts the known-good recovery at once
    [[ -e $EXP && $1 =~ ^(abort|watchdog|fence)- && $1 != watchdog-recovery ]] || return 0
    log "experiment open and the candidate failed ($1): starting the recovery of the known-good arm"
    systemctl --user start --no-block dsv41-recovery.service || log "could not start the recovery (its deadline still runs)"
}

restore_locked() {  # REASON; the caller holds the lock and has bound the window
    local reason=$1 problems=()
    log "restore ($reason)"
    touch "$STATE/aborting" 2>/dev/null || true
    ingress_close || log "ATTENTION: the client gate did not close (continuing the restore)"
    [[ -n ${DSV41_IN_WINDOW:-} ]] || systemctl --user stop dsv41-lil-serve.service 2>/dev/null || true
    systemctl --user stop dsv41-lil-dl0.service 2>/dev/null || true
    peer_probe systemctl --user stop dsv41-lil-dl1.service 2>/dev/null || true
    # A planned stop takes one last scrape; a failure-driven one (any other reason) never waits for it.
    [[ ! $reason =~ ^(manual|night|experiment-begin)$ ]] || save_metrics stop || log "no last metrics before the stop"
    if ! stop_candidate; then
        log "RESTORE INCOMPLETE: candidate not confirmed gone on both nodes"
        touch "$STATE/restore-incomplete"
        experiment_failed "$reason"
        exit 1
    fi
    systemctl --user stop dsv41-lil-memwatch0.service 2>/dev/null || true
    peer_probe systemctl --user stop dsv41-lil-memwatch1.service 2>/dev/null || true
    release_cache >> "$STATE/controller.log" 2>&1 || log "file cache release failed (continuing)"
    systemctl --user stop dsv41-lil-deadline.timer 2>/dev/null || true
    # Close only when the watchdogs and the timer are positively stopped on both nodes.
    stopped "$(unit_state here dsv41-lil-memwatch0.service)" || problems+=("head watchdog still active")
    stopped "$(unit_state peer_probe dsv41-lil-memwatch1.service)" || problems+=("worker watchdog not confirmed stopped")
    stopped "$(unit_state here dsv41-lil-deadline.timer)" || problems+=("dead-man timer still active")
    if (( ${#problems[@]} )); then
        log "RESTORE INCOMPLETE: candidate stopped, but ${problems[*]}; window left open"
        touch "$STATE/restore-incomplete"
        experiment_failed "$reason"
        exit 1
    fi
    rm -f "$STATE/fenced" "$LABEL_FILE" || { log "RESTORE INCOMPLETE: could not remove the window label"; exit 1; }
    touch "$STATE/stopped"
    [[ -n ${DSV41_IN_SUPERVISE:-} ]] || systemctl --user stop dsv41-lil-supervise.service 2>/dev/null || true
    log "candidate stopped on both nodes; window $LABEL closed ($reason)"
    experiment_failed "$reason"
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
    if [[ $reason == watchdog-* && -e $STATE/restore-incomplete ]]; then  # a bounded watchdog retry, counted here
        local tries
        tries=$(close_retries) || die "retry record of $LABEL unreadable; a person must look"
        (( tries < AUTO_CLOSE_RETRIES )) || die "$reason: $tries retries of $LABEL already used; a person must look"
        append_line "$STATE/close-retries" "$(date +%s)" || die "could not record the retry"
        log "$reason: retry $((tries + 1)) of $AUTO_CLOSE_RETRIES of an incomplete restore"
    fi
    restore_locked "$reason"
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
    units=$(systemctl --user list-units --plain --no-legend --state=active,activating,deactivating 'dsv41-lil-abort-*') \
        || { echo "cannot list abort units"; return; }
    [[ -z $units ]] || { echo "an abort is queued"; return; }
    candidate_healthy || echo "candidate /health is not ok"
}

candidate_status() {  # -> the /health JSON status, or "down" (transport or HTTP error) or "bad" (not that JSON)
    local out
    out=$(curl -fsS -m 10 "http://127.0.0.1:$API_PORT/health" 2>/dev/null) || { echo down; return; }
    /usr/bin/python3 -c 'import json, sys; print(json.loads(sys.argv[1])["status"])' "$out" 2>/dev/null || echo bad
}
candidate_healthy() { [[ $(candidate_status) == ok ]]; }

cmd_keep() {  # the candidate stays serving: disarm the dead-man timer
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
    log "window $LABEL kept: candidate stays serving, dead-man timer replaced by the health supervisor; 'window.sh restore' stops it"
}

worker_unit_state() {  # UNIT -> ActiveState on the worker, bounded in time; "unknown" on any failure
    local out
    out=$(timeout 25 "${SSH_IN[@]}" -n "$WORKER" "systemctl --user show $1 -p ActiveState --value" 2>/dev/null) \
        && [[ -n $out ]] || out=unknown
    echo "$out"
}

cmd_supervise() {  # LABEL; once keeping starts, stops the candidate when it is down
    local label=${1:-} cur rank_fails=0 health_fails=0 keep_fails=0 orphan_fails=0 s age h why
    [[ $label =~ ^lil-[0-9]{8}T[0-9]{6}Z$ ]] || die "supervise needs the window label"
    LABEL=$label; STATE="$R/windows/$label"
    export DSV41_IN_SUPERVISE=1  # restore then leaves this unit to exit by itself
    log "health supervisor up for $label (acts once the window is being kept)"
    # A supervisor that starts on a kept window (watchdog or systemd restart) has no health history: the
    # refund clock starts again.
    if [[ -e $STATE/kept ]]; then touch "$STATE/unhealthy" 2>/dev/null || true; fi
    while :; do
        # Only a confirmed close (label gone or replaced) ends supervision; a failed read is retried.
        [[ -e $LABEL_FILE ]] || break
        if ! cur=$(cat "$LABEL_FILE" 2>/dev/null); then sleep "$SUPERVISE_EVERY_S"; continue; fi
        [[ $cur == "$label" ]] || break
        why=""; h=""; s=""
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
                touch "$STATE/unhealthy" 2>/dev/null || true  # restarts the refund clock (refund_start)
                log "supervisor: /health $h ($health_fails of $SUPERVISE_HEALTH_FAILS)"
            fi
            (( keep_fails < 2 )) || why="keep interrupted after the dead-man timer was disarmed"
            (( rank_fails < SUPERVISE_RANK_FAILS )) || why="rank or watchdog down (ranks: $s, receipt age ${age}s)"
            (( health_fails < SUPERVISE_HEALTH_FAILS )) || why="/health failing for $health_fails checks"
        fi
        if [[ -n $why ]]; then
            log "SUPERVISE: candidate down ($why); stopping it"
            /bin/bash "$SELF" abort "candidate-down" "$label" || log "SUPERVISE: restore did not complete; a person must look"
            exit 0  # never loop on a failed restore
        fi
        # Only after a round in which everything was seen healthy, so it cannot delay a stop that is under way; at most
        # METRICS_TIMEOUT_S, and never a health signal.
        if [[ $h == ok && $s == "active active" ]] && (( rank_fails + health_fails + keep_fails == 0 )); then save_metrics || true; fi
        sleep "$SUPERVISE_EVERY_S"
    done
    log "health supervisor: window $label is closed; exiting"
}

cmd_serve() {  # [--auto] the rest of a fenced, downloading window, ending in keep instead of restore
    local step steps=(wait-download start wait-ready identity smoke keep) auto=0 rc
    (( $# <= 1 )) || die "serve takes only --auto"
    case ${1:-} in '') ;; --auto) auto=1 ;; *) die "serve takes only --auto" ;; esac
    export DSV41_IN_WINDOW=1
    # --auto always fences: the fence refuses any open window and a disarmed production under the lock,
    # so an automatic start can never take over a window. Its download resolves offline.
    if (( auto )); then export DSV41_AUTO=1; fi
    if (( auto )) || ! bind_window; then  # no open window: this controller owns the fence and the downloads too
        ( cmd_fence ) || { rc=$?; (( rc == 3 )) || experiment_failed abort-fence-failed; exit 1; }
        steps=(download "${steps[@]}")
    else  # continuing an open window: only the kit that fenced it, and never an automatic start
        [[ $(cat "$STATE/kit" 2>/dev/null) == "$KIT" ]] || die "window $LABEL was opened by another kit; continue it from that kit"
        [[ ! -e $STATE/auto ]] || die "window $LABEL is an automatic start; only its watchdog continues it"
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
    if (( auto )); then
        log "serve --auto complete: candidate serving (no bench)"
        ingress_sync || log "client gate not opened now (the watchdog retries)"
        return 0
    fi
    /bin/bash "$SELF" bench || { log "bench failed; candidate left serving (see the bench receipt)"; exit 1; }
    log "serve complete: candidate serving, bench receipt written"
}

timer_unit() {
    cat <<EOF
[Unit]
Description=DeepSeek production watchdog: start at boot and after a failure

[Timer]
OnStartupSec=${WATCHDOG_BOOT_S}s
OnUnitInactiveSec=${WATCHDOG_EVERY_S}s
AccuracySec=5s
Unit=dsv41-watchdog.service

[Install]
WantedBy=timers.target
EOF
}

service_unit() {
    cat <<EOF
[Unit]
Description=DeepSeek production watchdog check (kit $KIT)

[Service]
Type=oneshot
ExecStart=/bin/bash $SELF watchdog
TimeoutStartSec=${WATCHDOG_TIMEOUT_S}s
EOF
}

cmd_units() { timer_unit; echo; service_unit; }

wait_check_done() {  # wait for a running watchdog check (never kill one), with systemd's stop margin
    for _ in $(seq $(( (WATCHDOG_TIMEOUT_S + 120) / 5 ))); do
        stopped "$(unit_state here dsv41-watchdog.service)" && return 0
        sleep 5
    done
    stopped "$(unit_state here dsv41-watchdog.service)"
}

cmd_arm() {  # production: the watchdog timer, pinned to this staged kit, enabled for every boot
    # DSV41_RECOVERING: units only (recovery installed and checked the record itself, or something serves).
    # DSV41_ADOPT=TOKEN: verify the serving candidate's install, keep the old record until the commit.
    local d="$HOME/.config/systemd/user" why
    [[ $KIT == "$R/kit/"* ]] || die "arm only from a staged kit under $R/kit (never from a checkout)"
    tx_lock 60 || die "a recovery or another production change holds the production lock"
    [[ ! -e $EXP || -n ${DSV41_RECOVERING:-}${DSV41_ADOPT:-} ]] \
        || die "an experiment is open: use 'window.sh experiment end' (known-good) or 'experiment adopt' (candidate)"
    [[ ! -e $INHIBIT || -n ${DSV41_RECOVERING:-}${DSV41_ADOPT:-} ]] \
        || die "starts are off for this boot (window.sh night); 'window.sh resume' first"
    [[ $(loginctl show-user "$CLUSTER_USER" -p Linger --value 2>/dev/null) == yes ]] || die "linger is off on the head"
    [[ $(peer loginctl show-user "$CLUSTER_USER" -p Linger --value 2>/dev/null) == yes ]] || die "linger is not confirmed on the worker"
    if [[ -z ${DSV41_RECOVERING:-} ]]; then
        if [[ -z ${DSV41_ADOPT:-} ]]; then  # an ordinary arm installs this kit on both nodes, under the window lock
            mkdir -p "$R/windows" || die "cannot create $R/windows"
            lock_wait 60 || die "another controller command holds the window lock"
            { local_fn install_node && peer_fn install_node; } >/dev/null || die "install of this kit failed on a node"
            exec 9>&-
        fi
        record_known_good "$KG.next" || die "could not prepare the known-good record"
    fi
    # Re-arming (a kit upgrade): let a running check of the old kit finish first.
    systemctl --user stop dsv41-watchdog.timer 2>/dev/null || true
    stopped "$(unit_state here dsv41-watchdog.timer)" || die "the previous watchdog timer did not stop"
    wait_check_done || die "a watchdog check is still running"
    mkdir -p "$d"
    { timer_unit > "$d/.dsv41-watchdog.timer.tmp" && mv "$d/.dsv41-watchdog.timer.tmp" "$d/dsv41-watchdog.timer"; } \
        || die "could not write the timer unit"
    { service_unit > "$d/.dsv41-watchdog.service.tmp" && mv "$d/.dsv41-watchdog.service.tmp" "$d/dsv41-watchdog.service"; } \
        || die "could not write the service unit"
    systemctl --user daemon-reload || die "daemon-reload failed"
    # Outside an experiment the old record is retired first, so experiments refuse until this arm is
    # confirmed. Inside one (recovery, adoption) it stays: it is what the recovery restores.
    [[ -n ${DSV41_RECOVERING:-}${DSV41_ADOPT:-} ]] || rm -f "$KG" || die "could not retire the previous known-good record"
    if [[ -n ${DSV41_ADOPT:-} ]]; then  # the commit, under the window lock: re-check, enable, publish
        lock_wait 60 || die "window lock busy; adoption not committed (the recovery deadline still restores $(kg_get kit))"
        why=$(adopt_blocked "$ADOPT_LABEL")
        [[ -z $why ]] || die "adoption not committed: $why (the recovery deadline still restores $(kg_get kit))"
    fi
    if ! { systemctl --user enable --now dsv41-watchdog.timer && systemctl --user is-enabled --quiet dsv41-watchdog.timer \
        && [[ $(unit_state here dsv41-watchdog.timer) == active ]] \
        && { [[ -z ${DSV41_ADOPT:-} ]] || [[ -z $(adopt_blocked "$ADOPT_LABEL") ]]; } \
        && { [[ -n ${DSV41_RECOVERING:-} ]] || mv "$KG.next" "$KG"; }; }; then
        # An adoption that did not commit must not leave the candidate armed next to the recovery:
        # disarm it, or when that fails too, start the recovery of the known-good arm at once.
        if [[ -n ${DSV41_ADOPT:-} ]] && ! systemctl --user disable --now dsv41-watchdog.timer 2>/dev/null; then
            systemctl --user start --no-block dsv41-recovery.service || true
        fi
        die "watchdog timer not enabled and running, or the known-good record not published (experiments refuse to begin)"
    fi
    [[ -z ${DSV41_ADOPT:-} ]] || exec 9>&-
    if [[ -n ${DSV41_RECOVERING:-} ]]; then log "production re-armed with the known-good kit $KIT"; return 0; fi
    log "production armed (a first check runs now when ${WATCHDOG_BOOT_S}s since start have passed): every ${WATCHDOG_EVERY_S}s and ${WATCHDOG_BOOT_S}s after boot (kit $KIT)"
}

cmd_disarm() {  # no more automatic starts; whatever serves keeps serving (use restore to stop it)
    tx_lock 600 || die "a recovery or another production change holds the production lock"
    systemctl --user disable --now dsv41-watchdog.timer || die "could not disable the watchdog timer"
    stopped "$(unit_state here dsv41-watchdog.timer)" || die "watchdog timer still active"
    wait_check_done || die "a watchdog check is still running"
    # Barrier: an automatic start that fenced before the disable has published its label once this lock
    # is ours, so a following restore sees it; one that had not fenced yet refuses (production disarmed).
    mkdir -p "$R/windows"
    lock_wait 600 || die "lock not acquired in 10 min"
    exec 9>&-
    log "production disarmed: no automatic starts until 'window.sh arm'"
}

wd_note() {  # watchdog log line, written only when it differs from the previous one
    local f="$R/windows/watchdog.last" line="$*"
    if [[ -s $f && $(cat "$f" 2>/dev/null) == "$line" ]]; then return 0; fi
    printf '%s\n' "$line" > "$f" 2>/dev/null || true
    printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$line" >> "$R/windows/watchdog.log" 2>/dev/null || true
    printf 'watchdog: %s\n' "$line" >&2 || true
    attention_note "watchdog: $line"
}

auto_starts() {  # starts recorded in the last AUTO_START_WINDOW_S; future and malformed lines count too
    local ledger="$R/windows/auto-starts" now
    now=$(date +%s) && [[ $now =~ ^[0-9]+$ ]] || return 1
    [[ -e $ledger ]] || : > "$ledger" || return 1
    # Plain timestamps only, the format every staged kit reads: a refund removes its line (refund_start).
    awk -v now="$now" -v w="$AUTO_START_WINDOW_S" '!/^[0-9]+$/ {c++; next} $1 + 0 > now - w {c++} END {print c + 0}' "$ledger"
}

refund_start() {  # the bound window, kept with no failed health check for AUTO_START_REFUND_S, gives its start back (TODO P0-6)
    local ledger="$R/windows/auto-starts" ts kept bad now
    [[ -e $STATE/auto && -e $STATE/kept && ! -e $STATE/refunded ]] || return 0
    ts=$(cat "$STATE/auto") || return 1
    [[ -n $ts ]] || return 0  # a recovery or older-kit start holds no watchdog reservation
    [[ $ts =~ ^[0-9]+$ ]] || return 1
    kept=$(stat -c %Y "$STATE/kept") && now=$(date +%s) || return 1
    bad=0  # the supervisor's last failed health check, or its last restart
    if [[ -e $STATE/unhealthy ]]; then bad=$(stat -c %Y "$STATE/unhealthy") || return 1; fi
    [[ $kept =~ ^[0-9]+$ && $bad =~ ^[0-9]+$ && $now =~ ^[0-9]+$ ]] || return 1
    (( now - kept >= AUTO_START_REFUND_S && now - bad >= AUTO_START_REFUND_S )) || return 0
    candidate_healthy || return 0
    # Exactly this window's reservation, once: the audit file says whether it already went (a retry after a
    # failure below finds it there). Legacy kits keep reading the ledger, which holds only plain timestamps.
    if ! grep -qx "$ts" "$ledger.refunded" 2>/dev/null; then
        if [[ -e $ledger ]]; then
            awk -v ts="$ts" '!done && $0 == ts {done = 1; next} {print}' "$ledger" > "$ledger.tmp" \
                && mv "$ledger.tmp" "$ledger" || return 1
        fi
        append_line "$ledger.refunded" "$ts" || return 1
    fi
    touch "$STATE/refunded" || return 1
    wd_note "window $LABEL kept and healthy for $(( (now - kept) / 60 )) min: its automatic start no longer counts"
}

reserve_start() {  # record a start before it is launched and print its record; fails closed (a failed launch still counts)
    local ledger="$R/windows/auto-starts" now
    now=$(date +%s) && [[ $now =~ ^[0-9]+$ ]] || return 1
    # Repair a last line without its newline, so two starts never merge into one malformed line.
    append_line "$ledger" "$now" && echo "$now"
}

append_line() {  # FILE TEXT: append one line, first repairing a last line that lacks its newline
    local last
    if [[ -s $1 ]]; then
        last=$(tail -c 1 "$1") || return 1
        if [[ -n $last ]]; then printf '\n' >> "$1" || return 1; fi
    fi
    printf '%s\n' "$2" >> "$1"
}

close_retries() {  # retries of an incomplete restore recorded for the bound window; fails if unreadable
    local f="$STATE/close-retries"
    [[ -e $f ]] || { echo 0; return 0; }
    [[ -r $f ]] || return 1
    awk 'END {print NR}' "$f"
}

present() {  # UNIT -> 0 when it runs or is about to (a Restart= pause counts); unknown counts as present
    case $(unit_state here "$1") in inactive|failed) return 1 ;; *) return 0 ;; esac
}

closing() {  # 0 when a watchdog or memory-watchdog close (dsv41-lil-abort-*) runs or cannot be ruled out
    local units
    units=$(systemctl --user list-units --plain --no-legend --state=active,activating,deactivating 'dsv41-lil-abort-*') || return 0
    [[ -n $units ]]
}

window_boot() {  # -> this | earlier | unknown: was the bound window fenced in the current boot?
    local uuid='^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$' now id m up t
    now=$(cat /proc/sys/kernel/random/boot_id 2>/dev/null) || now=""
    [[ $now =~ $uuid ]] || { echo unknown; return; }
    if [[ -e $STATE/boot-id ]]; then
        id=$(cat "$STATE/boot-id" 2>/dev/null) || id=""
        [[ $id =~ $uuid ]] || { echo unknown; return; }
        if [[ $id == "$now" ]]; then echo this; else echo earlier; fi
        return
    fi
    # A window fenced by an older kit has no boot id: compare its fenced marker with the boot time.
    m=$(stat -c %Y "$STATE/fenced" 2>/dev/null) || m=""
    up=$(cut -d. -f1 /proc/uptime 2>/dev/null) || up=""
    t=$(date +%s 2>/dev/null) || t=""
    [[ $m =~ ^[0-9]+$ && $up =~ ^[0-9]+$ && $t =~ ^[0-9]+$ ]] || { echo unknown; return; }
    if (( m < t - up - 60 )); then echo earlier; else echo this; fi
}

launch_close() {  # REASON: the safe restore of the bound window in its own unit (no watchdog timeout)
    if systemd-run --user --collect --unit "dsv41-lil-abort-watchdog-$(date +%s)" -p RuntimeMaxSec="$CLOSE_MAX_S" \
        /bin/bash "$SELF" close "$1" "$LABEL"; then
        wd_note "window $LABEL: $1; closing it (the next check starts the recipe)"
    else
        wd_note "ATTENTION: could not launch the close of $LABEL ($1)"
    fi
}

cmd_close() {  # REASON LABEL (watchdog only): the safe restore, allowed to retry an incomplete one
    [[ ${1:-} =~ ^[a-z-]+$ && ${2:-} =~ ^lil-[0-9]{8}T[0-9]{6}Z$ ]] || die "close takes a reason and a window label"
    cmd_restore "watchdog-$1" "$2"
}

start_facts() {  # prints why a start must wait; nothing when both nodes pass (fence and the watchdog)
    local head worker
    head=$(node_facts) || true
    worker=$(peer_fn node_facts) || { echo "worker facts unavailable"; return; }
    facts_problem "$head" "$worker"
}

cmd_watchdog() {  # timer-driven and short; it never stops serving itself (only the client gate), and returns 0
    local n why tries sup problems ts
    mkdir -p "$R/windows"
    if [[ -e $INHIBIT ]]; then wd_note "automatic starts are off for this boot (window.sh night)"; return 0; fi
    # An unreadable unit state counts as present (fail closed), but a person is told (TODO M-5).
    if [[ $(unit_state here dsv41-lil-serve.service) == unknown ]]; then
        wd_note "ATTENTION: the state of dsv41-lil-serve.service cannot be read (systemd); waiting"; return 0
    fi
    if present dsv41-lil-serve.service; then wd_note "a serve is running"; return 0; fi
    if ! systemctl --user list-units --plain --no-legend 'dsv41-lil-abort-*' >/dev/null 2>&1; then
        wd_note "ATTENTION: the close units cannot be listed (systemd); waiting"; return 0
    fi
    if closing; then wd_note "a close is running"; return 0; fi
    lock_free || { wd_note "a controller command holds the lock"; return 0; }
    # Nothing is decided without the worker: a restore that cannot reach it would end incomplete.
    peer systemctl --user show-environment >/dev/null 2>&1 || { wd_note "worker unreachable; waiting"; return 0; }
    if bind_window; then
        if [[ -e $STATE/restore-incomplete ]]; then
            # A retry only stops and confirms; bounded per window and counted by the close itself, under the lock.
            if ! tries=$(close_retries) || (( tries >= AUTO_CLOSE_RETRIES )); then
                wd_note "ATTENTION: window $LABEL is still not closed after ${tries:-?} retries; a person must look"
                return 0
            fi
            launch_close retry-incomplete
            return 0
        fi
        if [[ -e $STATE/aborting ]]; then  # lock free, no close and no serve running: that restore died
            launch_close orphaned-restore; return 0
        fi
        case $(window_boot) in
            earlier) launch_close stale-after-reboot; return 0 ;;
            unknown) wd_note "ATTENTION: cannot tell when window $LABEL was opened; leaving it"; return 0 ;;
        esac
        if [[ -e $STATE/kept ]]; then
            sup=$(unit_state here dsv41-lil-supervise.service)
            if [[ $sup == unknown ]]; then
                wd_note "ATTENTION: the state of the supervisor of $LABEL cannot be read (systemd); waiting"; return 0
            fi
            if ! stopped "$sup"; then
                ingress_sync || true  # the gate follows the window: open for the known-good arm only
                # Best-effort upkeep after the gate, reported in the one line of this check.
                problems=""
                if [[ $sup == active ]]; then refund_start || problems+="; ATTENTION: could not refund the automatic start"; fi
                cap_logs || problems+="; ATTENTION: could not cap the logs"
                wd_note "kept and supervised: $LABEL; client gate $(unit_state here dsv41-ingress.socket)$problems"
                return 0
            fi
            # The supervisor's own thresholds decide health; the watchdog never judges a kept window.
            if systemd-run --user --collect --unit dsv41-lil-supervise -p Restart=on-failure -p RestartSec=10 \
                /bin/bash "$SELF" supervise "$LABEL"; then
                wd_note "supervisor of $LABEL was down; restarted it"
            else
                wd_note "ATTENTION: could not restart the supervisor of $LABEL"
            fi
            return 0
        fi
        if [[ -e $STATE/auto ]]; then launch_close automatic-start-died; return 0; fi
        wd_note "window $LABEL was opened by hand in this boot; leaving it"
        return 0
    fi
    if [[ -e $EXP && $(kg_get kit) != "$KIT" ]]; then
        wd_note "ATTENTION: an experiment is open and this kit is not the known-good kit; not starting"; return 0
    fi
    why=$(start_facts)
    if [[ -n $why ]]; then wd_note "ATTENTION: not starting: $why"; return 0; fi
    n=$(auto_starts) || { wd_note "ATTENTION: start record unreadable; not starting"; return 0; }
    if (( n >= AUTO_STARTS_MAX )); then
        wd_note "ATTENTION: $n automatic starts in the last $((AUTO_START_WINDOW_S / 3600)) h; waiting until the oldest leaves that period"
        return 0
    fi
    ts=$(reserve_start) || { wd_note "ATTENTION: could not record a start; not starting"; return 0; }
    if ! systemd-run --user --collect --unit dsv41-lil-serve --setenv=DSV41_START="$ts" /bin/bash "$SELF" serve --auto; then
        wd_note "ATTENTION: could not launch serve --auto (the start still counts)"; return 0
    fi
    wd_note "no open window: started serve --auto (automatic start $((n + 1)) of $AUTO_STARTS_MAX in $((AUTO_START_WINDOW_S / 3600)) h)"
}

store_node() {  # runs on each node: the shared store's manifest, one line per item
    set -euo pipefail
    local f v d list files=(trust.toml config.toml "$PUBLISHER_FILE")
    # This kit's publisher profile and every other one in the tree, so a missing rollback profile shows too.
    for f in "$R"/*-publisher.json; do  # glob results come sorted
        if [[ -e $f && ${f##*/} != "$PUBLISHER_FILE" ]]; then files+=("${f##*/}"); fi
    done
    for f in "${files[@]}"; do
        if [[ -e $R/$f ]]; then v=$(sha256sum "$R/$f"); printf '%s %s\n' "$f" "${v%% *}"; else printf '%s absent\n' "$f"; fi
    done
    # Every directory, file and link under cores/ and hf/ by name, type, size and time (no content hashing:
    # 192 GiB). Flare may create an empty cache directory; that shows here too.
    for d in cores hf; do
        list=$(cd "$R/$d" && find . -printf '%y %P %s %T@ %l\n' | LC_ALL=C sort)
        v=$(sha256sum <<<"$list")
        printf '%s %s entries %s\n' "$d" "${v%% *}" "$(grep -c . <<<"$list")"
    done
}

store_manifest() {  # both nodes' manifests, prefixed with the node
    local head worker
    head=$(local_fn store_node) && worker=$(peer_fn store_node) || return 1
    awk '{print "head " $0}' <<<"$head"; awk '{print "worker " $0}' <<<"$worker"
}

cmd_store() {  # [check FILE]
    local now
    case ${1:-} in
        '') store_manifest || die "store manifest unavailable" ;;
        check) [[ -s ${2:-} ]] || die "store check takes an earlier manifest file"
               now=$(store_manifest) || die "store manifest unavailable"
               if diff <(cat "$2") <(printf '%s\n' "$now"); then log "store unchanged since $2"
               else die "the shared store changed since $2 (lines above: < then, > now)"; fi ;;
        *) die "store takes no argument, or check FILE" ;;
    esac
}

cmd_probe() {  # serving stopped: both ranks resolve their cores offline with this kit's binary; the store must not change
    local before after rank where out failed=()
    mkdir -p "$R/windows"
    lock_wait 60 || die "another controller command holds the window lock"
    [[ ! -s $LABEL_FILE ]] || die "window $(cat "$LABEL_FILE") is open; probe only while serving is stopped"
    ! present dsv41-lil-serve.service || die "a serve is queued or running"
    [[ $(flare_procs here) == none && $(flare_procs peer_probe) == none ]] || die "a flare process runs on a node"
    echo "$FLARE_EXE_SHA256  $BIN" | sha256sum -c --quiet - || die "this kit's binary is not installed here (window.sh install)"
    [[ $(peer sha256sum "$BIN" | cut -d' ' -f1) == "$FLARE_EXE_SHA256" ]] || die "this kit's binary is not installed on the worker"
    before=$(store_manifest) || die "store manifest unavailable"
    for rank in 0 1; do  # a failed rank is reported after the store comparison, which runs regardless
        if [[ $rank == 1 ]]; then where=peer; else where=here; fi
        if out=$("$where" "$BIN" download "$REPO" --config "$R/config.toml" --revision "$REVISION" --offline \
            --tensor-parallel "$TENSOR_PARALLEL" --core-cache "$R/cores" --cache-dir "$R/hf" \
            --publisher-keys "$R/$PUBLISHER_FILE" --trust-store "$R/trust.toml" --rank "$rank" 2>&1); then
            log "probe rank $rank: $(tail -n 1 <<<"$out")"
        else
            failed+=("rank $rank did not resolve offline with $BIN: $(tail -n 3 <<<"$out")")
        fi
    done
    after=$(store_manifest) || die "store manifest unavailable after the resolve"
    if [[ $before != "$after" ]]; then
        diff <(printf '%s\n' "$before") <(printf '%s\n' "$after") || true
        die "the offline resolve with $BIN changed the shared store${failed:+ (and ${failed[*]})}"
    fi
    (( ${#failed[@]} == 0 )) || die "${failed[*]} (the shared store is unchanged)"
    log "probe: both ranks resolved offline with $BIN; the shared store is unchanged"
}

cap_log() {  # FILE: copy a log past LOG_CAP_MB to FILE.1 and empty it in place (node side, best effort)
    local f=$1 size
    size=$(stat -c %s "$f" 2>/dev/null) || return 0
    (( size > LOG_CAP_MB << 20 )) || return 0
    # The writers append (systemd append:, O_APPEND), so after the truncate they continue at the new end;
    # only lines written between the copy and the truncate are lost.
    cp -f "$f" "$f.1" && truncate -s 0 "$f"
}

cap_logs() {  # the bound window's rank, watchdog and controller logs on both nodes (TODO P0-7)
    local f rc=0
    for f in rank-0.log memwatch-0.log controller.log; do cap_log "$STATE/$f" || rc=1; done
    # Bounded: a worker whose disk stalls must not hold the watchdog (ssh keepalives only prove the link).
    # shellcheck disable=SC2016  # expanded by the worker's shell
    peer_timeout 60 /bin/bash -c 'for f in "$2/rank-1.log" "$2/memwatch-1.log"; do
        s=$(stat -c %s "$f" 2>/dev/null) || continue
        if [ "$s" -gt "$(( $1 << 20 ))" ]; then cp -f "$f" "$f.1" && truncate -s 0 "$f" || exit 1; fi
    done' _ "$LOG_CAP_MB" "$STATE" || rc=1
    return "$rc"
}

prune_node() {  # runs on each node: closed windows older than PRUNE_DAYS lose their logs; receipts stay
    # PRUNE_CUR is the open window the head names (the worker has no windows/current), never pruned.
    set -euo pipefail
    local d n=0 rc=0 py=${DSV41_PY:-/usr/bin/python3} list
    list=$(mktemp)
    # shellcheck disable=SC2064  # the path is fixed now
    trap "rm -f '$list'" RETURN
    find "$R/windows" -mindepth 1 -maxdepth 1 -type d -name 'lil-*' -mtime "+$PRUNE_DAYS" -print0 > "$list"
    while IFS= read -r -d '' d; do
        # Only a whole window folder of this tree: a name with a newline cannot split into other paths.
        [[ ${d%/*} == "$R/windows" && ${d##*/} =~ ^lil-[0-9]{8}T[0-9]{6}Z$ ]] || continue
        [[ ${d##*/} != "${PRUNE_CUR:-}" && ! -e $d/pruned ]] || continue
        if compgen -G "$d/memory-*.jsonl*" >/dev/null \
            && ! "$py" -c 'import json, sys; json.load(open(sys.argv[1]))' "$d/memory-summary.json" 2>/dev/null; then
            # The summary first: a window whose summary fails keeps its telemetry.
            if ! "$py" "$R/windows/.memwatch_report.py" --json "$d" > "$d/.memory-summary.tmp" \
                || ! "$py" -c 'import json, sys; json.load(open(sys.argv[1]))' "$d/.memory-summary.tmp"; then
                printf '%s: no memory summary for %s; left as it is\n' "$(hostname)" "${d##*/}" >&2
                rc=1; continue
            fi
            mv "$d/.memory-summary.tmp" "$d/memory-summary.json"
        fi
        rm -f "$d"/rank-*.log "$d"/rank-*.log.1 "$d"/memory-*.jsonl "$d"/memory-*.jsonl.1 "$d"/memwatch-*.log \
            "$d"/memwatch-*.log.1 "$d"/memwatch.py "$d"/download-*.log
        touch "$d/pruned"
        n=$((n + 1))
    done < "$list"
    printf '%s: %s window(s) pruned\n' "$(hostname)" "$n"
    return "$rc"
}

cmd_prune() {  # DAYS: on both nodes, the logs of closed windows older than DAYS (receipts and a memory summary stay)
    local days=${1:-} cur=""
    { [[ $days =~ ^[0-9]+$ ]] && (( days >= 7 )); } || die "prune takes a number of days, 7 or more"
    mkdir -p "$R/windows"
    lock_wait 60 || die "another controller command holds the window lock"  # no window opens meanwhile
    install -m 0644 "$KIT/memwatch_report.py" "$R/windows/.memwatch_report.py" || die "cannot stage the report"
    # shellcheck disable=SC2016  # expanded by the worker's shell
    peer_in /bin/bash -c 'cat > "$1.tmp" && mv "$1.tmp" "$1"' _ "$R/windows/.memwatch_report.py" \
        < "$KIT/memwatch_report.py" || die "cannot stage the report on the worker"
    if [[ -e $LABEL_FILE ]]; then cur=$(cat "$LABEL_FILE") || die "cannot read the open window"; fi
    [[ -z $cur || $cur =~ ^lil-[0-9]{8}T[0-9]{6}Z$ ]] || die "the open window label is unreadable"
    PRUNE_DAYS=$days PRUNE_CUR=$cur local_fn prune_node || die "prune failed on the head"
    { printf 'PRUNE_DAYS=%s\nPRUNE_CUR=%s\n' "$days" "$cur"; fn_script prune_node; } \
        | "${SSH_IN[@]}" "$WORKER" bash -s || die "prune failed on the worker"
}

cmd_attention() {  # [ack]: the lines a person must read, or acknowledge them all (TODO P0-6)
    case ${1:-} in
        '') if [[ -s $ATTN ]]; then cat "$ATTN"; else echo "nothing needs attention"; fi ;;
        ack) mkdir -p "$R/production" || die "cannot create $R/production"
             [[ -s $ATTN ]] || { echo "nothing to acknowledge"; return 0; }
             # Under the writers' lock: archived, then emptied, with no line written in between.
             ( exec 4>>"$ATTN.lock" && flock -w 10 4 && cat "$ATTN" >> "$ATTN.acked" && : > "$ATTN" ) \
                 || die "could not acknowledge; nothing was removed"
             # A fault the watchdog still sees is reported again at its next check, not hidden by the ack.
             rm -f "$R/windows/watchdog.last"
             echo "acknowledged (kept in $ATTN.acked)" ;;
        *) die "attention takes no argument or ack" ;;
    esac
}

# --- Client gate, night stop and core inspection (TODO P0-4, P0-2) ------------------------------
# Clients reach the server only through INGRESS_PORT: a transient systemd-socket-proxyd forward to
# API_PORT that the controller opens for the known-good arm alone. Both gate units are bound
# (BindsTo) to rank 0's unit, so whatever stops that rank (any controller version, an abort, the
# memory watchdog) takes the gate down with it, and the gate cannot outlive the arm it was opened
# for. Transient units vanish at a reboot, so every boot starts with the gate closed. Benchmarks
# talk to API_PORT directly.

gate_listening() {  # 0 when something listens on the gate port; an unreadable socket table counts as listening
    local out
    out=$(ss -ltnH "sport = :$INGRESS_PORT" 2>/dev/null) || return 0
    [[ -n $out ]]
}

gate_serves() {  # 0 when /health answers ok through the gate (end to end, not just a listening socket)
    local body
    body=$(curl -fsS -m 10 "http://127.0.0.1:$INGRESS_PORT/health" 2>/dev/null) || return 1
    [[ $body == '{"status":"ok"}' ]]
}

ingress_close() {  # stop the forward (open client connections end too); 0 only when nothing listens
    # Both units: the proxy holds the listening socket after the socket unit stops.
    systemctl --user stop dsv41-ingress.socket dsv41-ingress.service 2>/dev/null || true
    stopped "$(unit_state here dsv41-ingress.socket)" && stopped "$(unit_state here dsv41-ingress.service)" \
        && ! gate_listening
}

bench_running() {  # 0 while a bench of the bound window holds its bench lock (cmd_bench, fd 6)
    [[ -e $STATE/.bench.lock ]] || return 1
    ! ( exec 8>"$STATE/.bench.lock" && flock -n 8 ) 2>/dev/null
}

ingress_blocked() {  # prints why the gate must stay closed; prints nothing when it may open
    if [[ -e $INHIBIT ]]; then echo "automatic starts are off for this boot (window.sh night)"; return; fi
    if [[ -e $EXP ]]; then echo "an experiment is open"; return; fi
    [[ -s $KG && $(kg_get kit) == "$KIT" ]] || { echo "this kit is not the known-good kit"; return; }
    [[ $(kg_get argv) == "$(common_argv | sha256sum | cut -d' ' -f1)" ]] \
        || { echo "the known-good record holds other serving arguments"; return; }
    bind_window || { echo "no window is open"; return; }
    [[ $(cat "$STATE/kit" 2>/dev/null) == "$KIT" ]] || { echo "window $LABEL was not started by this kit"; return; }
    [[ -e $STATE/kept && ! -e $STATE/aborting && ! -e $STATE/restore-incomplete ]] \
        || { echo "window $LABEL is not kept"; return; }
    [[ $(window_boot) == this ]] || { echo "window $LABEL was not opened in this boot"; return; }
    if closing; then echo "a close is running"; return; fi
    if bench_running; then echo "a bench of window $LABEL is running"; return; fi
    [[ $(unit_state here dsv41-lil-r0.service) == active ]] || { echo "rank 0 is not active"; return; }
    candidate_healthy || echo "/health is not ok"
}

ingress_sync() {  # open the gate when nothing blocks it, else close it; under the window lock, in a subshell
    (
        { mkdir -p "$R/windows" && lock_wait 60; } || { log "client gate: window lock busy; unchanged"; exit 1; }
        why=$(ingress_blocked) || why="the gate rule could not be evaluated"
        bind_window || true  # for the log line only
        if [[ -n $why ]]; then
            ingress_close || { log "ATTENTION: client gate did not close ($why)"; exit 1; }
            exit 0
        fi
        [[ $(unit_state here dsv41-ingress.socket) == active ]] && gate_serves && exit 0
        ingress_close || { log "ATTENTION: client gate: a stale forward did not stop"; exit 1; }
        if ! err=$(systemd-run --user --collect --unit dsv41-ingress \
            --socket-property=ListenStream="127.0.0.1:$INGRESS_PORT" \
            --socket-property=BindsTo=dsv41-lil-r0.service --socket-property=After=dsv41-lil-r0.service \
            -p BindsTo=dsv41-lil-r0.service -p After=dsv41-lil-r0.service \
            /usr/lib/systemd/systemd-socket-proxyd "127.0.0.1:$API_PORT" 2>&1); then
            log "ATTENTION: client gate did not open: $err"; exit 1
        fi
        if ! gate_serves; then
            if ingress_close; then log "ATTENTION: client gate opened but /health failed through it; closed again"
            else log "ATTENTION: client gate opened, /health failed through it, and it did NOT close"; fi
            exit 1
        fi
        log "client gate open: 127.0.0.1:$INGRESS_PORT -> $API_PORT (window $LABEL)"
    )
}

cmd_ingress() {  # open | close | status
    local why
    case ${1:-} in
        open) ingress_sync || die "client gate not synchronised"
              [[ $(unit_state here dsv41-ingress.socket) == active ]] || die "client gate stays closed: $(ingress_blocked)" ;;
        close) ingress_close || die "client gate did not close"
               log "client gate closed (the watchdog reopens it at its next check of a kept known-good window)" ;;
        status) why=$(ingress_blocked) || why="the gate rule could not be evaluated"
                echo "client gate: socket $(unit_state here dsv41-ingress.socket), proxy $(unit_state here dsv41-ingress.service)," \
                     "listening $(gate_listening && echo yes || echo no), health through it $(gate_serves && echo ok || echo no);" \
                     "may open: $(if [[ -n $why ]]; then echo "no ($why)"; else echo yes; fi)" ;;
        *) die "ingress takes open, close or status" ;;
    esac
}

cmd_night() {  # planned stop (power-off): no automatic start until the next boot, gate closed, serving stopped
    tx_lock 600 || die "a recovery or another production change holds the production lock"
    [[ ! -e $EXP ]] || die "an experiment is open: end or adopt it first (window.sh experiment end|adopt)"
    touch "$INHIBIT" || die "could not write the boot-scoped start inhibitor $INHIBIT"
    # Stop, never disable: the timer stays enabled and runs again after the next boot.
    systemctl --user stop dsv41-watchdog.timer || die "could not stop the watchdog timer"
    stopped "$(unit_state here dsv41-watchdog.timer)" || die "watchdog timer still active"
    wait_check_done || die "a watchdog check is still running"
    # Barrier: a start queued before the inhibitor has published its label once this lock is ours (fences
    # refuse from now on: automatic ones and hand-started ones alike, until resume or the next boot).
    mkdir -p "$R/windows"
    ( lock_wait 600 ) || die "window lock not acquired in 10 min"
    ingress_close || die "client gate did not close"
    # A subshell, like every other caller: the restore's window lock (fd 9) must not outlive it, or a close
    # or dead-man restore waiting for that lock could never finish while night waits for it below.
    ( cmd_restore night ) || die "the night restore failed"
    local busy
    for _ in $(seq 12); do  # bounded: a close or dead-man restore that already fired may still be ending
        busy=$(night_busy) || busy="the unit state could not be read"
        [[ -n $busy ]] || break
        sleep 5
    done
    [[ -z $busy ]] || die "$busy; night not confirmed"
    [[ $(flare_procs here) == none && $(flare_procs peer_probe) == none ]] || die "a flare process still runs on a node"
    log "night: serving stopped on both nodes, gate closed; no automatic start until the next boot ('window.sh resume' undoes it)"
}

night_busy() {  # prints what still runs or is queued after the night restore; nothing when all is quiet
    local u jobs
    for u in dsv41-lil-serve.service dsv41-lil-deadline.service; do
        present "$u" && { echo "$u is still running or queued"; return; }
    done
    if closing; then echo "a close (dsv41-lil-abort-*) is still running"; return; fi
    jobs=$(systemctl --user list-jobs --no-legend --plain "dsv41-lil-*" "dsv41-ingress*") || return 1
    [[ -z $jobs ]] || echo "systemd jobs are pending: $(echo "$jobs" | awk '{print $2}' | tr '\n' ' ')"
}

cmd_resume() {  # undo a night stop without a reboot: remove the inhibitor and start the (still enabled) timer
    tx_lock 60 || die "a recovery or another production change holds the production lock"
    rm -f "$INHIBIT" || die "could not remove $INHIBIT"
    systemctl --user is-enabled --quiet dsv41-watchdog.timer || die "production is not armed; use 'window.sh arm'"
    systemctl --user start dsv41-watchdog.timer || die "could not start the watchdog timer"
    log "resume: automatic starts allowed again; the next watchdog check starts serving"
}

inspect_rank() {  # WHERE RANK CORE: flare inspect of that rank's own core on its node, JSON on stdout (TODO P0-2)
    "$1" "$BIN" --config "$R/config.toml" inspect "$3" --core-cache "$R/cores" --deployment "$DEPLOYMENT" \
        --rank "$2" --all --json --publisher-keys "$R/$PUBLISHER_FILE" --trust-store "$R/trust.toml"
}

cmd_inspect() {  # OUTDIR CORE0 CORE1: both ranks' core descriptions, under the window lock, only while nothing serves
    local out=${1:-} c0=${2:-} c1=${3:-} tmp final f
    [[ $out == /* && $c0 == "$R/cores/"* && $c1 == "$R/cores/"* ]] || die "inspect takes OUTDIR CORE0 CORE1 (absolute; cores under $R/cores)"
    mkdir -p "$R/windows" "$out" || die "cannot create $out"
    lock_wait 60 || die "another controller command holds the window lock"  # no fence or download starts meanwhile
    [[ ! -s $LABEL_FILE ]] || die "window $(cat "$LABEL_FILE") is open; inspect only while serving is stopped (after experiment begin or night)"
    ! present dsv41-lil-serve.service || die "a serve is queued or running"
    [[ $(flare_procs here) == none && $(flare_procs peer_probe) == none ]] \
        || die "a flare process runs on a node; inspect only while serving is stopped (after experiment begin or night)"
    final="$out/inspect-$(date -u +%Y%m%dT%H%M%SZ)"
    [[ ! -e $final ]] || die "$final exists; inspect again in a second"
    tmp=$(mktemp -d "$out/.inspect.XXXXXX") || die "cannot create a temporary folder in $out"
    inspect_rank here 0 "$c0" > "$tmp/inspect-rank0.json" || die "rank 0 inspect failed (partial output in $tmp)"
    inspect_rank peer 1 "$c1" > "$tmp/inspect-rank1.json" || die "rank 1 inspect failed (partial output in $tmp)"
    for f in "$tmp/inspect-rank0.json" "$tmp/inspect-rank1.json"; do
        /usr/bin/python3 -c 'import json,sys; json.load(open(sys.argv[1]))' "$f" || die "$f is not JSON"
    done
    # One rename publishes both files together; readers take only inspect-<timestamp> folders.
    mv "$tmp" "$final" || die "could not publish $final"
    log "inspect: $final/inspect-rank0.json, $final/inspect-rank1.json"
}

# --- Recovery transaction (TODO P0-1) ---------------------------------------------------------

tx_lock() {  # SECS: the production transaction lock (experiment begin/adopt, recover, arm, disarm); reentrant
    [[ -z ${DSV41_TX:-} ]] || return 0
    mkdir -p "$R/production" || return 1
    exec 7>"$R/production/.lock" || return 1
    flock -w "$1" 7 || return 1
    DSV41_TX=1
}

record_known_good() {  # FILE: the launch manifest of this kit (both nodes already installed by it)
    local cfg wcfg bin wbin
    cfg=$(sha256sum "$R/config.toml" | cut -d' ' -f1) && wcfg=$(peer sha256sum "$R/config.toml" | cut -d' ' -f1) \
        && bin=$(sha256sum "$BIN" | cut -d' ' -f1) && wbin=$(peer sha256sum "$BIN" | cut -d' ' -f1) || return 1
    [[ -n $cfg && $cfg == "$wcfg" ]] || { log "config.toml differs between the nodes"; return 1; }
    # Recovery reinstalls and compares, so the record holds only a config the install reproduces.
    [[ $cfg == "$(config_text | sha256sum | cut -d' ' -f1)" ]] || { log "config.toml is not the one install writes"; return 1; }
    [[ $bin == "$FLARE_EXE_SHA256" && $wbin == "$FLARE_EXE_SHA256" ]] || { log "flare executable digest"; return 1; }
    mkdir -p "$R/production" || return 1
    {
        echo "kit=$KIT"
        echo "argv=$(common_argv | sha256sum | cut -d' ' -f1)"
        echo "bin=$bin"
        echo "config=$cfg"
        echo "revision=$REVISION"
        echo "deployment=$DEPLOYMENT"
        echo "armed=$(date -u +%FT%TZ)"
        echo "adopt=${DSV41_ADOPT:-}"
    } > "$1"
}

kg_get() { sed -n "s/^$1=//p" "$KG" 2>/dev/null; }  # KEY -> value from the known-good record

armed_kit() {  # -> the staged kit the enabled, running production watchdog runs; fails otherwise
    systemctl --user is-enabled --quiet dsv41-watchdog.timer || return 1
    [[ $(unit_state here dsv41-watchdog.timer) == active ]] || return 1
    watchdog_unit_kit
}

watchdog_unit_kit() {  # -> the kit the installed production watchdog unit runs, armed or not
    sed -n 's|^ExecStart=/bin/bash \(.*\)/window\.sh watchdog$|\1|p' "$HOME/.config/systemd/user/dsv41-watchdog.service" 2>/dev/null
}

rc_note() {  # recovery log line (journal and $R/windows/recovery.log)
    printf '[%s] recover: %s\n' "$(date -u +%FT%TZ)" "$*" >> "$R/windows/recovery.log" 2>/dev/null || true
    printf 'recover: %s\n' "$*" >&2 || true
    attention_note "recover: $*"
}

recovery_timer() {  # CALENDAR (UTC, systemd syntax) -> the deadline timer: one calendar time, nothing else
    cat <<EOF
[Unit]
Description=DeepSeek recovery deadline: restore the known-good arm

[Timer]
OnCalendar=$1
Persistent=true
AccuracySec=5s
Unit=dsv41-recovery.service

[Install]
WantedBy=timers.target
EOF
}

recovery_service() {  # KIT -> the recovery unit: retries itself on failure; a reboot mid-experiment runs it
    # Type=oneshot: SIGTERM, SIGINT, SIGHUP and SIGPIPE are failures, not clean exits, so Restart=on-failure
    # also restarts a recovery killed by a signal (only `systemctl stop` ends it). Never add
    # RestartForceExitStatus=: systemd 255 refuses to load a oneshot unit that sets it (TODO P0-1b).
    cat <<EOF
[Unit]
Description=DeepSeek recovery transaction (known-good kit $1)
StartLimitIntervalSec=0

[Service]
Type=oneshot
ExecStart=/bin/bash $1/window.sh recover
Restart=on-failure
RestartSec=${RECOVER_RETRY_S}s
TimeoutStartSec=${RECOVER_MAX_S}s

[Install]
WantedBy=default.target
EOF
}

recovery_disable() {  # end of an experiment: no deadline, no boot run, positively confirmed
    systemctl --user disable --now dsv41-recovery.timer 2>/dev/null || return 1
    systemctl --user disable dsv41-recovery.service 2>/dev/null || return 1
    systemctl --user clean --what=state dsv41-recovery.timer 2>/dev/null || true
    [[ $(systemctl --user is-enabled dsv41-recovery.timer 2>/dev/null) == disabled \
        && $(systemctl --user is-enabled dsv41-recovery.service 2>/dev/null) == disabled ]]
}

flare_procs() {  # WHERE -> none | running | unknown, for any flare run or download of this runtime tree
    procs "$1" "$R/bin/.*/flare (run|download)"
}

known_good_window() {  # the bound window is an automatic start of this (known-good) kit, this boot, not closing
    [[ $(cat "$STATE/kit" 2>/dev/null) == "$KIT" && -e $STATE/auto && ! -e $STATE/aborting && $(window_boot) == this ]]
}

adopt_blocked() {  # LABEL -> why that window cannot be adopted by this kit now; nothing when it can
    bind_window "$1" || { echo "window $1 is no longer open"; return; }
    [[ $(cat "$STATE/kit" 2>/dev/null) == "$KIT" ]] || { echo "window $LABEL was not started by this kit ($KIT)"; return; }
    [[ -e $STATE/kept ]] || { echo "the candidate window $LABEL is not kept"; return; }
    keep_blocked
}

cmd_experiment_begin() {  # [DURATION]: 10m to 72h, default EXPERIMENT_MAX_S
    local dur=${1:-} secs=$EXPERIMENT_MAX_S kgkit d="$HOME/.config/systemd/user" deadline cal
    if [[ -n $dur ]]; then
        [[ $dur =~ ^([0-9]{1,4})([mh])$ ]] || die "experiment begin takes a duration such as 90m or 6h"
        secs=$((10#${BASH_REMATCH[1]}))
        if [[ ${BASH_REMATCH[2]} == m ]]; then secs=$((secs * 60)); else secs=$((secs * 3600)); fi
        (( secs >= 600 && secs <= 259200 )) || die "experiment duration must be 10m to 72h"
    fi
    tx_lock 60 || die "a recovery or another production change holds the production lock"
    [[ -s $KG ]] || die "no known-good record; arm the known-good kit (this kit version or newer) first"
    kgkit=$(kg_get kit)
    [[ $kgkit == "$R/kit/"* && -f $kgkit/window.sh ]] || die "known-good kit '$kgkit' is missing"
    grep -qx 'RECOVERY_FORMAT=1' "$kgkit/window.conf" || die "known-good kit $kgkit has no recovery support"
    [[ ! -e $EXP ]] || die "an experiment is already open (window.sh experiment status)"
    [[ $(armed_kit) == "$kgkit" ]] || die "production is not armed with the known-good kit $kgkit"
    [[ ! -e $INHIBIT ]] || die "starts are off for this boot (window.sh night); 'window.sh resume' first"
    deadline=$(( $(date +%s) + secs ))
    cal=$(date -u -d "@$deadline" '+%Y-%m-%d %H:%M:%S UTC') || die "cannot format the deadline"
    # The recovery is registered and enabled before anything is disarmed, from a clean unit state.
    systemctl --user stop dsv41-recovery.timer dsv41-recovery.service 2>/dev/null || true
    systemctl --user reset-failed dsv41-recovery.timer dsv41-recovery.service 2>/dev/null || true
    mkdir -p "$d" "$R/production"
    { recovery_timer "$cal" > "$d/.dsv41-recovery.timer.tmp" && mv "$d/.dsv41-recovery.timer.tmp" "$d/dsv41-recovery.timer"; } \
        || die "could not write the recovery timer"
    { recovery_service "$kgkit" > "$d/.dsv41-recovery.service.tmp" && mv "$d/.dsv41-recovery.service.tmp" "$d/dsv41-recovery.service"; } \
        || die "could not write the recovery service"
    systemctl --user daemon-reload || die "daemon-reload failed"
    systemctl --user clean --what=state dsv41-recovery.timer 2>/dev/null || true
    systemctl --user enable dsv41-recovery.service || die "could not enable the boot-time recovery"
    systemctl --user enable --now dsv41-recovery.timer || die "could not enable the recovery deadline"
    [[ $(unit_state here dsv41-recovery.timer) == active ]] || die "recovery deadline is not active"
    { printf 'begin=%s\ndeadline=%s\ncandidate_kit=%s\nknown_good=%s\n' "$(date -u +%FT%TZ)" "$cal" "$KIT" "$kgkit" \
        > "$EXP.tmp" && mv "$EXP.tmp" "$EXP"; } || die "could not write the experiment marker (production unchanged)"
    rm -f "$R/production/recovery-attempts" "$R/production/recovering"
    log "experiment open: recovery of $kgkit armed for $cal and at the next boot"
    # Under the window lock, so a gate sync that read the rule before the marker existed cannot open after this.
    ( lock_wait 60 && ingress_close ) || die "the client gate did not close; 'window.sh experiment end' restores production"
    cmd_disarm
    ( cmd_restore experiment-begin ) || die "production not stopped cleanly; 'window.sh experiment end' restores it"
    [[ $(flare_procs here) == none && $(flare_procs peer_probe) == none ]] \
        || die "a flare process is still running on a node; 'window.sh experiment end' restores production"
    log "experiment ready: production stopped on both nodes; start the candidate with its own kit's serve"
}

cmd_experiment_end() {
    [[ -e $EXP ]] || die "no experiment is open"
    log "experiment end: running the recovery of the known-good arm now"
    systemctl --user start dsv41-recovery.service || log "the first recovery run did not finish the experiment"
    cmd_experiment_status
    [[ ! -e $EXP ]] || die "the experiment is still open; recovery service: $(unit_state here dsv41-recovery.service) (see recovery.log)"
}

cmd_experiment_adopt() {  # owner go only: the serving candidate becomes the known-good arm
    local why token
    [[ $KIT == "$R/kit/"* ]] || die "adopt only from a staged kit under $R/kit (never from a checkout)"
    tx_lock 60 || die "a recovery or another production change holds the production lock"
    [[ -e $EXP ]] || die "no experiment is open"
    ! present dsv41-recovery.service || die "a recovery is running"
    [[ ! -e $R/production/recovering ]] || die "a recovery is in progress (window.sh experiment status)"
    bind_window || die "no candidate window is open"
    token=$(sed -n 's/^adopt_token=//p' "$EXP" | tail -n 1) || die "experiment marker unreadable"
    if [[ -n $token && $(kg_get adopt) == "$token" ]]; then
        die "the adoption of $(kg_get kit) is already committed; 'window.sh experiment end' finishes it"
    fi
    ADOPT_LABEL=$LABEL
    why=$(adopt_blocked "$ADOPT_LABEL"); [[ -z $why ]] || die "not adopting: $why"
    # Recorded first with a fresh token. The arm writes the token into the new record at its commit, so a
    # recovery after a crash finishes a committed adoption and rolls back any other (same kit included).
    token="$(date +%s)-$$-$RANDOM"
    { { grep -v '^adopt' "$EXP" || true; printf 'adopting=%s\nadopt_token=%s\n' "$KIT" "$token"; } > "$EXP.tmp" \
        && mv "$EXP.tmp" "$EXP"; } || die "could not record the adoption"
    DSV41_ADOPT=$token cmd_arm
    rm -f "$EXP"
    recovery_disable || die "candidate armed, but the recovery units are still enabled; run 'window.sh recover' from $(kg_get kit)"
    log "experiment adopted: $KIT is the known-good arm; window $LABEL keeps serving"
    ingress_sync || log "client gate not opened now (the watchdog retries)"
}

cmd_experiment_status() {
    if [[ -e $EXP ]]; then echo "experiment open:"; sed 's/^/  /' "$EXP"; else echo "no experiment open"; fi
    echo "recovery timer: $(unit_state here dsv41-recovery.timer), service: $(unit_state here dsv41-recovery.service)"
    echo "known-good: $(kg_get kit) (armed $(kg_get armed)); production armed with: $(armed_kit || echo none)"
    echo "automatic starts: $(auto_starts || echo '?') of $AUTO_STARTS_MAX used in the last $((AUTO_START_WINDOW_S / 3600)) h"
    echo "attention: $( [[ -e $ATTN ]] || { echo 0; exit; }; awk 'END {print NR}' "$ATTN" 2>/dev/null || echo '?') unacknowledged line(s) (window.sh attention)"
    tail -n 5 "$R/windows/recovery.log" 2>/dev/null || true
}

cmd_experiment() {
    case ${1:-} in
        begin) cmd_experiment_begin "${2:-}" ;;
        end) cmd_experiment_end ;;
        adopt) cmd_experiment_adopt ;;
        status) cmd_experiment_status ;;
        *) die "experiment takes begin [DURATION], end, adopt or status" ;;
    esac
}

recover_launch() {  # 0 launched; 1 retry later; 2 a person must look (cap reached, record unusable)
    local f="$R/production/recovery-attempts" n=0
    if [[ -e $f ]]; then
        n=$(awk 'END {print NR}' "$f") || { rc_note "ATTENTION: recovery start record unreadable; a person must look"; return 2; }
    fi
    (( n < RECOVER_ATTEMPTS )) || { rc_note "ATTENTION: $n recovery starts used; a person must look"; return 2; }
    append_line "$f" "$(date +%s)" || { rc_note "ATTENTION: cannot record a recovery start; a person must look"; return 2; }
    if systemd-run --user --collect --unit dsv41-lil-serve /bin/bash "$SELF" serve --auto; then
        rc_note "launched serve --auto (recovery start $((n + 1)) of $RECOVER_ATTEMPTS)"
        return 0
    fi
    rc_note "could not launch serve --auto (recovery start $((n + 1)) of $RECOVER_ATTEMPTS still counts)"
    return 1
}

cmd_recover() {  # exit 0: done, or a person must look; non-zero: systemd runs it again after RECOVER_RETRY_S
    local deadline cfg wcfg why adopting token tries rc
    mkdir -p "$R/windows" "$R/production" || return 1
    tx_lock 900 || { rc_note "the production lock is busy; retrying"; return 1; }
    if [[ ! -e $EXP ]]; then
        rc_note "no experiment open; disabling the recovery units"
        rm -f "$R/production/recovering" || { rc_note "could not remove the recovering marker; retrying"; return 1; }
        recovery_disable || { rc_note "could not confirm the recovery units disabled; retrying"; return 1; }
        return 0
    fi
    adopting=$(sed -n 's/^adopting=//p' "$EXP" | tail -n 1)
    token=$(sed -n 's/^adopt_token=//p' "$EXP" | tail -n 1)
    if [[ -n $adopting ]]; then
        if [[ -n $token && $(kg_get adopt) == "$token" && $(kg_get kit) == "$adopting" ]]; then  # committed
            [[ $(armed_kit) == "$adopting" ]] || systemctl --user enable --now dsv41-watchdog.timer || true
            [[ $(armed_kit) == "$adopting" ]] \
                || { rc_note "ATTENTION: adoption of $adopting committed, but its watchdog is not running; retrying"; return 1; }
            rm -f "$EXP" "$R/production/recovering" || return 1
            rc_note "finished the adoption of $adopting"
            recovery_disable || return 1
            return 0
        fi
        rc_note "adoption of $adopting was not committed; restoring the known-good arm instead"
        rc=0; grep -v '^adopt' "$EXP" > "$EXP.tmp" || rc=$?  # 1: no other line, still a valid marker
        { (( rc <= 1 )) && mv "$EXP.tmp" "$EXP"; } || return 1
    fi
    [[ $(kg_get kit) == "$KIT" ]] || { rc_note "ATTENTION: $KIT is not the known-good kit $(kg_get kit); a person must look"; return 0; }
    # One owner: a production watchdog of another kit (an adoption that did not commit) is disarmed first,
    # so it cannot start its own kit while this recovery runs.
    why=$(watchdog_unit_kit) || why=""  # no unit installed: nothing to disarm
    if [[ -n $why && $why != "$KIT" ]]; then
        systemctl --user disable --now dsv41-watchdog.timer || { rc_note "could not disarm the watchdog of $why; retrying"; return 1; }
        { stopped "$(unit_state here dsv41-watchdog.timer)" && wait_check_done; } \
            || { rc_note "the watchdog of $why is still running; retrying"; return 1; }
        rc_note "disarmed the production watchdog of $why"
    fi
    # Fail closed while a host is unreachable; recovery time counts from when both answer.
    peer systemctl --user show-environment >/dev/null 2>&1 || { rc_note "ATTENTION: worker unreachable; recovery waits for it"; return 1; }
    touch "$R/production/recovering" || return 1  # from here on, manual fences refuse
    # Barrier: a fence that passed the marker check before it existed has published its window once the
    # window lock is ours, so step 1 sees it; any later manual fence refuses.
    lock_wait 600 || { rc_note "the window lock is busy; retrying"; return 1; }
    exec 9>&-
    # 1. Any window that is not an automatic start of this kit in this boot is stopped through the safe restore.
    if bind_window && ! known_good_window; then
        if [[ -e $STATE/restore-incomplete ]] && { ! tries=$(close_retries) || (( tries >= AUTO_CLOSE_RETRIES )); }; then
            rc_note "ATTENTION: window $LABEL is still not closed after ${tries:-?} retries; a person must look"
            return 0
        fi
        ( cmd_restore watchdog-recovery "$LABEL" ) || { rc_note "restore of $LABEL incomplete; retrying"; return 1; }
        if bind_window; then rc_note "window $LABEL still open after the restore; retrying"; return 1; fi
    fi
    if ! bind_window; then
        # 2. Nothing serves: restore the known-good manifest on both nodes (this kit's own install).
        ! present dsv41-lil-serve.service || { rc_note "a serve unit runs with no open window; retrying"; return 1; }
        [[ $(flare_procs here) == none && $(flare_procs peer_probe) == none ]] \
            || { rc_note "a flare process runs with no window open; retrying"; return 1; }
        { local_fn install_node && peer_fn install_node; } >/dev/null \
            || { rc_note "ATTENTION: known-good install failed on a node; retrying"; return 1; }
        cfg=$(sha256sum "$R/config.toml" | cut -d' ' -f1) || cfg=""
        wcfg=$(peer sha256sum "$R/config.toml" | cut -d' ' -f1) || wcfg=""
        [[ -n $cfg && $cfg == "$(kg_get config)" && $wcfg == "$cfg" ]] \
            || { rc_note "ATTENTION: config.toml does not match the known-good record; retrying"; return 1; }
        [[ $(common_argv | sha256sum | cut -d' ' -f1) == "$(kg_get argv)" ]] \
            || { rc_note "ATTENTION: rendered argv differs from the known-good record; a person must look"; return 0; }
    fi
    # 3. Exactly one owner: this kit armed (repaired whenever it is not, without touching what serves).
    if [[ $(armed_kit) != "$KIT" ]]; then
        ( DSV41_RECOVERING=1 cmd_arm ) || { rc_note "ATTENTION: re-arming the known-good kit failed; retrying"; return 1; }
    fi
    if ! bind_window && ! present dsv41-lil-serve.service; then
        systemctl --user start dsv41-watchdog.service || true  # its check starts the recipe within its budget
    fi
    if ! bind_window && ! present dsv41-lil-serve.service; then  # budget spent or check failed: recovery's own start
        ! closing || { rc_note "a close is running; retrying"; return 1; }
        why=$(start_facts); [[ -z $why ]] || { rc_note "ATTENTION: not starting: $why; retrying"; return 1; }
        rc=0; recover_launch || rc=$?
        (( rc != 2 )) || return 0
        (( rc == 0 )) || return 1
    fi
    deadline=$((SECONDS + RECOVER_SERVE_S))
    while present dsv41-lil-serve.service && (( SECONDS < deadline )); do
        if bind_window && ! known_good_window; then rc_note "window $LABEL is not a known-good start; retrying"; return 1; fi
        sleep 15
    done
    # 4. Verify: an automatic start of this kit, kept, a smoke that passed for this start, /health ok,
    #    the recorded executable on both ranks (identity already matched the live argv to this kit's render).
    if ! bind_window || ! known_good_window || [[ ! -e $STATE/kept || ! $STATE/smoke-ok -nt $STATE/started ]] \
        || ! candidate_healthy; then
        rc_note "known-good not serving yet; retrying in ${RECOVER_RETRY_S}s"
        return 1
    fi
    { grep -qx "rank0_exe_sha256=$(kg_get bin)" "$STATE/identity.txt" \
        && grep -qx "rank1_exe_sha256=$(kg_get bin)" "$STATE/identity.txt"; } \
        || { rc_note "ATTENTION: serving binary differs from the known-good record; retrying"; return 1; }
    [[ $(armed_kit) == "$KIT" ]] || { rc_note "known-good serving but not armed; retrying"; return 1; }
    rm -f "$EXP" "$R/production/recovering"
    rc_note "recovered: known-good $KIT serving (window $LABEL); experiment closed"
    recovery_disable || { rc_note "could not confirm the recovery units disabled; retrying"; return 1; }
    ingress_sync || rc_note "client gate not opened now (the watchdog retries)"
}

[[ ${BASH_SOURCE[0]} == "$0" ]] || return 0  # sourced by the tests: functions only

case "${1:-}" in
    install) cmd_install ;;
    preflight) cmd_preflight ;;
    serve) shift; cmd_serve "$@" ;;
    arm) cmd_arm ;;
    disarm) cmd_disarm ;;
    watchdog) cmd_watchdog ;;
    units) cmd_units ;;
    experiment) shift; cmd_experiment "$@" ;;
    recover) cmd_recover ;;
    ingress) cmd_ingress "${2:-}" ;;
    night) cmd_night ;;
    resume) cmd_resume ;;
    inspect) shift; cmd_inspect "$@" ;;
    attention) cmd_attention "${2:-}" ;;
    prune) cmd_prune "${2:-}" ;;
    store) shift; cmd_store "$@" ;;
    probe) cmd_probe ;;
    close) cmd_close "${2:-}" "${3:-}" ;;
    keep) cmd_keep ;;
    supervise) cmd_supervise "${2:-}" ;;
    fence) cmd_fence "${2:-}" ;;
    download) cmd_download ;;
    wait-download) cmd_wait_download ;;
    start) cmd_start ;;
    wait-ready) cmd_wait_ready ;;
    identity) cmd_identity ;;
    smoke) shift; cmd_smoke "$@" ;;
    bench) shift; cmd_bench "$@" ;;
    sessions) shift; cmd_sessions "$@" ;;
    metrics) shift; cmd_metrics "$@" ;;
    stop) cmd_stop ;;
    restore) cmd_restore manual ;;
    abort) log "ABORT: ${2:-unspecified}"; cmd_restore "abort-${2:-unspecified}" "${3:-}" ;;
    render) shift; render "$@" ;;
    *) echo "usage: window.sh {install|preflight|serve [--auto]|arm|disarm|watchdog|units|experiment begin [DURATION]|end|adopt|status|recover|close REASON LABEL|ingress open|close|status|night|resume|inspect OUTDIR CORE0 CORE1|attention [ack]|prune DAYS|store [check FILE]|probe|keep|supervise LABEL|fence [SECS]|download|wait-download|start|wait-ready|identity|smoke|bench|sessions|metrics [TAG]|stop|restore|abort REASON [LABEL]|render RANK CORE}" >&2; exit 2 ;;
esac
