# DeepSeek-V4.1-Flash-1214 window (2x DGX Spark, Flare)

The production recipe for the cluster. Since 2026-12-31 it serves aliasocracy's
`WARMIND-1214-BVT33-PAIR8K-DUO-v4.0-Flare-GB10-TP2` core (gb10 branch, commit `1beb7a3d`, v4.2 core
`gb10-tp2-202612300611`, deployment `gb10-tp2-cluster`, `--max-concurrency 16`; publisher profile
`warmind-publisher.json`, key `dc259b77...`) on the official Flare v0.8.0 release binary pinned in
`window.conf`, across both Sparks. The production watchdog (below) starts it at boot and after a failure.

The previous core, Local Inference Lab's `DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE` (commit
`72eace01`, 8 slots, profile `lil-publisher.json`), stays in the core cache; kits `c2c1ffa13f5c` (v0.7.11) and
`4f20e9f9162b` (v0.8.0) serve it as the rollback. Figures on this page that name 8 slots, `72eace01` or
v0.7.11 describe that core and are kept as history.

## GLM is never loaded (owner decision, 2026-12-26)

The cluster serves DeepSeek only. Since Wave D (TODO M-1a) this controller holds no GLM code: a restore stops the
candidate on both nodes and closes the window, nothing else. GLM's units stay disabled and masked on the head in
`~/.config/systemd/user.control` (undo in the workspace STATUS.md), so neither an older kit nor a reboot can
start it.

## What runs where

| Item | Value |
|---|---|
| Runtime tree (both nodes) | `/home/nvidia/dsv41-flare` (owner `nvidia`) |
| Engine | official `flare-linux-arm64.tgz` from tag v0.8.0 (commit `73a95ac8`; v0.7.11, commit `bf94837e`, before TODO P2-0); archive and extracted executable sha256 pinned in `window.conf` |
| Core | downloaded per rank with `flare download --rank N --tensor-parallel 2` at the pinned revision; each rank serves the cache entry its own download printed, with `--prestaged --tensor-parallel 2 --deployment gb10-tp2-cluster` (Flare's mode for independently acquired rank-local cores) |
| Trust | publisher profile pinned by sha256; signing key pinned by fingerprint; private `trust.toml` and `config.toml` under the runtime tree (`~/.config/flare` is never read or written) |
| Serving | rank 0 on the head, rank 1 on the worker, each given its own core path, loopback port 8002, rendezvous on the fabric at port 29810, `--memory-limit -10G` (see History below) `--kv-cache-limit memory --embedding-table-storage disk --embedding-table-cache-size 1GiB` (model card settings), plus `--max-concurrency 16` (WARMIND, the publisher's benchmark server; the LIL rollback kit keeps 8) |
| Units | every candidate unit is transient (`dsv41-lil-*`); rank and watchdog units have lifetime cap `RANK_MAX_S` (now `infinity`, see serve), downloads `DOWNLOAD_TIMEOUT_S`; each rank is bound (`BindsTo=`) to its own node's memory watchdog. The persistent units are the production watchdog timer and service on the head (`window.sh arm`) and, during an experiment, the recovery timer and service (`window.sh experiment begin`) |

## Procedure

1. Commit, then on the Mac run `windows/lil-gb10/stage.sh`. It copies exactly the committed files,
   plus the pinned tokenizer, to `/home/nvidia/dsv41-flare/kit/<commit>/` on the head. That folder is
   never overwritten. The tokenizer is not in Git: download `tokenizer.json` from
   `deepseek-ai/DeepSeek-V4.1-Flash-1214` at revision `8108c1f477ea07125394e8be834696f6f9b13cfe` and point `TOKENIZER=` at it (the
   default is `../inputs-isolated/base-meta/tokenizer.json` next to the checkout). `stage.sh` refuses
   a file whose sha256 differs from `TOKENIZER_SHA256` in `window.conf`.
2. No downtime: `window.sh install`, then `window.sh preflight`. Preflight checks, on both nodes:
   the pinned executable digest, kernel, driver, `vm.min_free_kbytes`, publisher and config, disk
   space, and that no stray candidate process, unit or open window label exists. It also checks
   the tokenizer digest. Any probe that fails to answer fails preflight.
3. The window, in one unit so a dropped ssh session cannot cut it:
   `systemd-run --user --collect --unit dsv41-lil-serve /bin/bash <kit>/window.sh serve`.
   With no open window, `serve` fences and starts the downloads itself, then runs the rest (see
   below). Any failure before `keep` runs `abort`, which stops the candidate and closes the window.
   - The separate `fence` and `download` commands are for attended work only: if `download` fails
     on its own, nothing closes the window until a person runs `window.sh abort` (or the dead-man timer).
   - Every download resolves offline from the prepared local core, manual ones too (TODO M-6), so a
     candidate binary never downloads into the shared store. The first download of a new revision is
     a manual one with `DSV41_ONLINE=1` exactly (any other value stays offline), passed into the unit:
     `systemd-run --user --collect --setenv=DSV41_ONLINE=1 --unit dsv41-lil-serve ... serve`.
4. Receipts: `/home/nvidia/dsv41-flare/windows/<label>/` on the head (and the rank-1 and download
   logs on the worker). Copy them redacted into `receipts/` of the working folder.

Fence order, all under one lock: the node checks, the client gate confirmed closed, the dead-man timer
armed, the window label published, the window marked fenced. A failure after the label is published
restores at once.

## Keeping the candidate serving (`serve`)

Owner decision on 2026-12-26: the candidate stays on the cluster after it comes up, so work can
continue on the serving recipe. `window.sh serve` runs, in order:

1. wait for the downloads, start, wait for ready, identity, smoke;
2. `keep`, under the lock:
   - it requires a smoke run that passed for this start;
   - it starts the health supervisor (unit `dsv41-lil-supervise`);
   - it confirms that both ranks, both watchdogs and the supervisor are active, that candidate
     `/health` reports `ok` (parsed as JSON), and that no abort or dead-man restore is running.

   It then marks `keeping`, disarms the dead-man timer, checks again, and marks the window `kept`;
3. the speed smoke (G4).

- **After keep, the health supervisor replaces the dead-man timer.** About every 15 s it checks
  three things: candidate `/health` (`ok` or `sleeping`), whether the head watchdog's receipt is
  still advancing, and both rank units (the worker probe is capped at 25 s). The local checks run
  first, so a hung worker probe cannot hide them. It stops the candidate in any of four cases:
  - a rank or the head watchdog is down for 2 checks;
  - `/health` fails for 8 checks in a row, which takes about 2-3 minutes depending on how quickly
    each probe fails (each failure is logged);
  - a `keep` stopped after disarming the timer, with nobody holding the lock;
  - a restore stopped part-way, shown by an `aborting` marker with nobody holding the lock for 3
    checks.

  An abort never retries a restore on record as incomplete; only the production watchdog's bounded
  close (three times per window) or a person does. The supervisor
  exits when the window closes, and after one restore attempt (it never loops on a failed one).
  A restore started elsewhere also stops it.
- **Failure handling.** A failure before `keep` aborts and closes the window. A benchmark failure
  after `keep` is only logged; if the server really died, the supervisor closes the window. A memory
  watchdog breach kills the rank at once and closes the window.
- **Lifetime.** Rank and watchdog units have no lifetime cap (`RANK_MAX_S=infinity`).
- **A kept window refuses** `serve`, `start` and `download`, so they cannot tear down the serving
  candidate. To measure again, open an experiment (`window.sh experiment begin`) and run
  `window.sh bench` there: a bench refuses while the client gate is open.
- **The window stays open.** `window.sh restore` stops the candidate at any time, through the same
  safe restore. With production armed (next section), a reboot is handled by the watchdog.
- **Gate.** `kept` means G1-G3 passed. G4 is complete only when a full bench receipt exists. G5
  stays pending until the restore.

## Production: start at boot, recover after a failure (owner request 2026-12-26)

`window.sh arm`, run once from a staged kit as `nvidia` on the head, checks that linger is on for
`nvidia` on both nodes. It then installs two persistent user units pinned to that kit (`window.sh units`
prints them) and enables the timer. On a host that has been up more than 180 s, enabling runs a
first check at once.

- `dsv41-watchdog.timer` runs the check 180 s after the user manager starts. With linger, that is
  boot, with no login. Later checks run 120 s after each one ends.
- `dsv41-watchdog.service` runs `window.sh watchdog` once. The check is short and stops no serving
  unit itself (it may open or close the client gate, below): every close runs in its own `dsv41-lil-abort-watchdog-*` unit, capped at
  `CLOSE_MAX_S` (2 h). A close killed at the cap leaves its window marked aborting, so the next
  check closes it again. It decides nothing while a serve or any close (`dsv41-lil-abort-*`, the memory
  watchdog's too) runs, while another command holds the lock, or while the worker is unreachable.
  Then, in this order:
  - **incomplete restore:** retried up to `AUTO_CLOSE_RETRIES` (3) times per window, counted by the
    close itself under the lock. A retry only stops the candidate and confirms it gone. This covers a worker reboot:
    the head's memory watchdog aborts, the restore cannot reach the worker and stops incomplete, and
    the retry finishes once the worker is back. After the retries: ATTENTION, a person must look.
  - **orphaned restore** (the window is marked aborting, but no close and no lock holder): closed again.
  - **window from an earlier boot** (the fence records the boot id; an older kit's window is dated by
    its `fenced` marker): closed.
  - **kept window of this boot:** if its supervisor is gone, it is restarted. The watchdog never closes
    a kept window for its health; the supervisor's thresholds do (two rank checks, eight `/health`
    checks). It does read `/health` to decide whether the client gate may be open.
  - **automatic window of this boot whose serve unit is gone:** closed.
  - **window opened by hand in this boot:** left alone.
  - **no open window:** a preflight of both nodes. It checks the pinned binary and publisher
    profile, `vm.min_free_kbytes`, disk, no stray candidate process, and the same kernel, driver and
    config on both. A failure logs ATTENTION and waits. Then the start budget, then `serve --auto`
    in the `dsv41-lil-serve` unit.
- `serve --auto` always fences, so it refuses an open window under the lock. It is the same path as `serve`: fence, start, readiness,
  identity, smoke, keep. Its fence marks the window `auto`, under the lock and before the label is
  published, and refuses when production is disarmed. It resolves the core with `--offline` from
  the local cache (no Hugging Face at boot) and skips the bench.
- **Start budget:** at most `AUTO_STARTS_MAX` (3) automatic starts in any `AUTO_START_WINDOW_S`
  (6 h), counted in `windows/auto-starts`. A start is recorded before its unit is launched, and
  nothing launches if the record cannot be written; a failed launch still counts. Future and
  malformed lines count. When the budget is spent, the watchdog logs ATTENTION and starts again
  only after the oldest start is more than 6 h old. A start that served well is given back (start
  refund, below).
- **Logs:** `windows/watchdog.log` and the journal, one line per change of state.
- **Stopping production on purpose:** `window.sh disarm`, then `window.sh restore`. Disarm waits for
  a running check, then takes the lock once. So an automatic start has either published its window
  (restore then stops it) or will refuse at its fence. `window.sh arm` turns production back on.
- **Before any experiment** (a bench, a treatment): use `window.sh experiment begin` (next section),
  never a bare disarm. It keeps a way back to the known-good arm armed for the whole experiment.
- **Upgrading the kit:** stage the new kit and run its `window.sh arm`. That re-pins the units and
  waits for a running check of the old kit. Then run `window.sh restore`; the watchdog starts the new
  kit at its next check, within about two minutes. A kit that pins a new core revision must download it
  first (a manual `DSV41_ONLINE=1` serve inside an experiment): automatic starts resolve offline only.

- **Every start checks the node facts.** The fence of every start (`serve`, `fence`, and
  `serve --auto`) runs the same both-node check as the watchdog and refuses before it opens a window:
  `vm.min_free_kbytes`, at least `MIN_DISK_FREE_GB` free disk (TODO P0-7), and a `config.toml` that is
  the one this kit installs, not only the same on both nodes (TODO M-6).

## Experiments and recovery (TODO P0-1)

`window.sh arm` first runs its own kit's install on both nodes, under the window lock. It then
prepares the **known-good launch manifest**: the staged kit, and the sha256 of the rendered common
argv, of the executable and of `config.toml` (equal on both nodes), plus the revision and
deployment. It retires the previous record, enables the watchdog, and only then publishes the new
record in `production/known-good`. A failed arm leaves either the old record (nothing changed yet)
or none, so an experiment refuses to begin. Every experiment runs inside a recovery transaction that
returns to that arm.

Two locks. The production lock (`production/.lock`) serialises `experiment begin`, `experiment
adopt`, `recover`, `arm`, `disarm`, `night` and `resume`, and each one re-checks its state once it holds it. The window
lock (`windows/.lock`) serialises every window change (fence, start, keep, restore). A production
change takes the window lock only briefly and after its own, never the other way round. Every window
records the kit that fenced it (`kit` in the window folder). Only that kit starts its ranks or
continues it with `serve`, and nobody continues an automatic start by hand.

- `window.sh experiment begin [DURATION]` (`90m`, `6h`; 10 minutes to 72 hours; default 6 h). It
  needs the record, and production armed with the recorded kit, whose `window.conf` declares
  `RECOVERY_FORMAT=1`. **First** it installs and enables two units pinned to the known-good kit, from
  a clean unit state, so they survive a reboot:
  - `dsv41-recovery.timer`: one calendar deadline and nothing else. `Persistent=true` makes a
    deadline that passes while the host is off fire at boot. A monotonic trigger would fire at
    enable: a startup delay already lies in the past mid-boot, and an inactivity delay counts from
    the service's last run, even one from an earlier experiment.
  - `dsv41-recovery.service`: runs that kit's `window.sh recover`. It is enabled for
    `default.target`, so a reboot mid-experiment runs it at boot. It retries itself
    (`Restart=on-failure`, every `RECOVER_RETRY_S`, no start limit).

  **Then** it writes `production/experiment`, disarms production and stops serving (the safe
  restore), and checks that no flare process is left on either node. Start the candidate with its
  own staged kit's `serve`. `keep`, bench and soak do not touch the recovery.
- **A failed candidate recovers at once.** During an experiment, every failure-driven close starts
  the recovery: a failed fence or step, a memory breach, the supervisor, the dead-man deadline, or a
  watchdog close. A refused start does not: an open window, a busy lock, or a recovery in progress.
  Neither does a manual `window.sh restore`, so the candidate can be tried again.
- **While a recovery runs**, manual fences refuse (exit 3). An automatic start (`serve --auto`)
  always needs production armed (enabled and running) with its own kit, checked under the window
  lock before it creates anything. While an experiment is open it also needs its kit to be the
  known-good one (the watchdog checks this before it spends a start), so a candidate armed by an
  adoption that died before its commit cannot start itself.
- `window.sh experiment end` runs the recovery now. `window.sh experiment status` shows the
  marker, the units, the armed kit and the last recovery lines.
- `window.sh experiment adopt` (owner go only) must run from the kit that started the kept window,
  with no recovery running and every keep check passing. It records the adoption with a fresh token
  first. It then verifies the candidate's install on both nodes (no reinstall while it serves) and
  writes the candidate's watchdog units, keeping the old record. The record accepts only the
  `config.toml` the install writes, so a later recovery can reproduce it. The commit runs under the
  window lock: it re-checks the window, enables the candidate's watchdog, re-checks the window once
  more and publishes the new record, which carries the token. If any of that fails, it disarms the
  candidate's watchdog again, and if even that fails it starts the recovery at once. Only after the
  commit does it disable the recovery. A second `adopt` after a committed one refuses, and
  `experiment end` finishes it. A recovery run after a crash finishes an adoption whose token is in the record (re-enabling
  its watchdog if needed), and rolls back any other one, same kit included, to the old record.
- `window.sh arm` refuses while an experiment is open; use `experiment end` or `experiment adopt`.

`window.sh recover` runs only from the known-good kit and only while an experiment is open. It exits
0 when it is done, or when a person must look. A non-zero exit makes systemd run it again after
`RECOVER_RETRY_S`. It logs to `windows/recovery.log` and the journal. Each run is idempotent:

1. A production watchdog of another kit (an adoption that did not commit) is disarmed first, and a
   running check is waited for. While the worker does not answer, it logs ATTENTION and retries. Recovery time counts from when
   both hosts answer.
2. It marks the recovery (`production/recovering`), then takes the window lock once, so a fence
   that started before the marker has published its window. Any open window that is not an
   automatic start of the known-good kit in this boot is stopped through the safe restore, with
   bounded retries of an incomplete one; once those are spent it stops for a person. A known-good
   start that the watchdog launched in this boot is left alone.
3. When no window is open (and no serve unit is still running, else it retries), it re-runs the known-good kit's install on both nodes, in a fresh bash, so
   `set -e` holds. That restores the config, executable and publisher profile. It then checks
   `config.toml` and the rendered argv against the record.
4. If production is not armed (enabled and running) with the known-good kit, it re-arms it. That
   only rewrites and enables the watchdog units: no install, the record unchanged, what serves untouched.
   When nothing serves, it runs one watchdog check, which starts `serve --auto` within the watchdog's
   budget. If that budget is spent, recovery checks the node facts and launches `serve --auto`
   itself, at most `RECOVER_ATTEMPTS` (3) times per experiment. A failed node check costs no
   attempt, and an unreadable start record stops it for a person.
5. It waits up to `RECOVER_SERVE_S` for the start to reach `keep`, and retries at once if a window
   that is not a known-good start appears meanwhile. It then requires an automatic
   start of the known-good kit that is kept and not closing, a smoke that passed for that start,
   `/health` ok, the recorded executable on both ranks, and production armed with that kit. Only then
   does it close the experiment and disable the recovery units. A cleanup that fails is retried, and
   the next run, finding no experiment, finishes it.

## Client gate, night stop and core inspection (TODO P0-4, P0-2)

**Client gate.** Clients never talk to port `API_PORT` (8002). They use `INGRESS_PORT` (8012, loopback
only), a forward to 8002 that `window.sh` opens with `systemd-run` as the transient units
`dsv41-ingress.socket` and `dsv41-ingress.service` (`systemd-socket-proxyd`). Benchmarks and the
smoke test use 8002 directly. The Mac client tunnel forwards its local port to spark1 port 8012.

- **When it opens.** All of these must hold:
  - no night inhibitor and no experiment;
  - this kit is the known-good kit, with the recorded serving arguments;
  - the open window is this kit's, kept, from this boot, not closing, and not being benchmarked;
  - rank 0 is active and `/health` is ok.

  The gate is confirmed open only when `/health` answers through 8012. `serve --auto`,
  `experiment adopt`, a finished recovery and every watchdog check of a kept window bring the gate in
  line with that rule.
- **Bound to rank 0.** Both units are bound (`BindsTo`) to `dsv41-lil-r0.service`. Whatever stops
  that rank stops the gate with it: a restore, an abort, the memory watchdog, or an older controller
  version that knows nothing about the gate. The gate cannot be opened while that unit is absent.
  This was verified on systemd 255.
- **When it closes.** Every fence, automatic ones included, confirms the gate is closed before
  anything starts. The gate also closes on every restore (before the candidate stops),
  `experiment begin` (under the window lock) and `night`. A close stops both units, because the proxy
  keeps the listening socket after the socket unit stops. Then it confirms that nothing listens on 8012.
- **After a reboot.** Transient units vanish at a reboot, so after every boot the gate stays closed
  until production serves again.
- **Benchmarks.** `window.sh bench` first checks, under the window lock, that the gate is closed, and
  refuses if it is open, so asking for a bench never disconnects a client. It then takes the window's
  bench lock, which the benchmark process inherits: every gate sync stays closed while it runs, even if
  the controller shell dies, and a second bench of the same window is refused. It fails if the gate
  is open afterwards or the window changed. Benchmark inside an experiment.
- **By hand.** `window.sh ingress status|open|close` shows the gate, or opens and closes it. `open`
  still follows the rule above, and the watchdog reopens a gate that was closed by hand.
- **Mixed kit versions.** A kit older than this one has no gate code. While such a kit is the
  known-good arm, the gate stays closed (fail closed). When such a kit runs an experiment against
  this one, the rank-0 binding closes the gate as production stops.
- **Recovery that runs out of attempts.** This needs a person (P0-1). If the watchdog later starts
  production while the experiment marker remains, the gate stays closed. `window.sh experiment end`
  from the known-good kit closes the experiment, and the gate opens.

**Night stop.** `window.sh night`, run from the known-good kit (Mac: `bin/night.sh`):

1. It refuses while an experiment is open.
2. It writes the boot-scoped inhibitor `/run/user/<uid>/dsv41-no-auto-start`. Every fence (automatic
   or by hand), the watchdog, `arm` and `experiment begin` refuse while it exists.
3. It stops the watchdog timer for this boot. It never disables it, so the timer runs again after the
   next boot.
4. It waits for a running check, then takes the window lock as a barrier against a start that was
   already queued.
5. It closes the gate and restores (stops serving). Then it confirms that no serve or close
   unit and no flare process is left on either node. It waits up to a minute for a close or dead-man
  restore that already fired, and for pending systemd jobs of the serving and gate units.

The inhibitor is on tmpfs, so a power-off clears it. Without a reboot, `window.sh resume` removes it
and starts the timer again.

**Core inspection.** `window.sh inspect OUTDIR CORE0 CORE1` runs `flare inspect --all --json` for each
rank's own core on its node.

- It holds the window lock throughout, and refuses while a window is open, a serve is queued, or any
  flare process runs, because inspect opens the core cache.
- It writes both files into a temporary folder, checks that both are JSON, and publishes them with
  one rename as a new `OUTDIR/inspect-<UTC time>/` folder. A folder of that name holds a complete pair;
  nothing is ever overwritten.

`tools/graph_report.py RANK0.json RANK1.json` (rank 0 first) then works in two steps:

1. It checks that both files come from one signed TP2 core (same envelope digest, model, selected
   deployment and cluster, as Flare's rank-zero check requires). Then it validates each catalog
   against the per-graph rules of Flare v0.7.11 and v0.8.0 that the JSON carries. In Flare, an invalid graph
   fails the whole load.
2. It replays graph selection for each MTP draft limit (7, 5, 3) at concurrency 8 and 16. It prints
   pass or fail, the deepest retained packed graph per batch, and the core facts later arms depend on.

A PASS is a shape-level necessary condition, not a load guarantee. Some rules cannot be checked from
the inspect JSON: raw packed capacities, the completion-token capacity, output bindings and confidence
widths. Diffusion and audio graphs are not modelled. The report and its JSON list these limits.

## Memory watchdog (TODO P1-13)

Each node's watchdog samples every 0.5 s and writes one line per second, plus every line that
trips or warns. It reads MemAvailable, less any driver memory booked as reclaimable kernel memory
(KReclaimable above SReclaimable; equal on our nodes, so in practice MemAvailable). The earlier
trips are unchanged: one sample under 5 GiB, two in a row under 7 GiB, swap growth over 4 GiB, and
lost worker telemetry.

- **Fall rate.** It trips when memory is projected to cross `RATE_FLOOR_GIB` (5) within
  `RATE_HORIZON_S` (2 s) on two consecutive samples, both taken after arming (the first armed sample is only the baseline). It counts only after `wait-ready` has seen the
  API and `/health` and created `rate-armed` on both nodes, so the startup ramp (about 100 GiB in
  two minutes) cannot trip it. `RATE_MODE=shadow` only logs `would_fire`; switch it to `enforce`
  after 24 h of production with the would-have-fired lines reviewed. In the recorded traces, memory
  never falls faster than 0.19 GiB/s after ready. At 8.5 GiB the rule needs about 1.75 GiB/s.
- **Pressure.** PSI `memory full avg10` is logged with every line, and from 10% the line carries
  `warn`. It never kills.
- A process blocked in a GB10 device allocation may not die even on SIGKILL, so the watchdog is a
  backstop. The real guard is admission: never start a load that does not fit.

## Attention, start refund, bounded disk and the shared store (Wave D)

- **Attention (TODO P0-6).** Every line that asks for a person (`ATTENTION`, "a person must look") from the
  controller, the watchdog check or the recovery is also appended to `production/attention`, once per
  repeat. `window.sh attention` prints them, `window.sh attention ack` moves them to
  `production/attention.acked` (under a short lock the writers share, so no line is lost). A fault the
  watchdog still sees is written again at its next check. `bin/morning.sh` shows the lines and
  `window.sh experiment status` the count. An unreadable unit state (a systemd fault), the serve unit's or
  the supervisor's, still blocks the watchdog, but now says so as an ATTENTION.
- **Start refund (TODO P0-6).** The watchdog passes each start's record (its time in
  `windows/auto-starts`) into the window it launches. When that window has been kept, supervised and free
  of failed `/health` checks for `AUTO_START_REFUND_S` (30 min), and is healthy at the check, exactly that
  record leaves the ledger and is written to `windows/auto-starts.refunded`. A recovery start carries no
  record and refunds nothing. The ledger keeps the plain format of earlier kits, so a rollback kit reads
  it unchanged. Rehearsals and a good morning start no longer leave the day without an automatic restart.
  `window.sh experiment status` prints the budget.
- **Bounded logs (TODO P0-7).** The memory watchdog rotates its own log past `MEMWATCH_MAX_MB` (64 MB; one
  old `.1` file is kept; about 16 MB a day), so no reader has to reopen anything. The watchdog check copies
  a rank, watchdog or controller log past `LOG_CAP_MB` (256 MB) to `<log>.1` and empties it in place (the
  writers append, so they continue at the new end). `window.sh prune DAYS` (7 or more) removes the logs of
  closed windows older than that on both nodes; the receipts stay, with a `memory-summary.json`. The head
  names its open window to both nodes (the worker keeps no label), and a window whose summary cannot be
  written keeps its logs. The rank logs are capped only from the watchdog check, the worker's within 60 s.
- **Memory report (TODO P1-13b).** `memwatch_report.py WINDOW...` prints per window and node the lines,
  `would_fire` (and the worker's, forwarded to the head as `worker_would_fire`), warnings, breaches, the
  lowest available and raw MemAvailable, and the swap-out delta (`pswpout`, reset-aware). It reproduces
  `receipts/wave-a-20261227/memwatch-shadow.txt`. `RATE_MODE=enforce` waits for 24 h of production with
  zero `would_fire` lines.
- **Recovery restarts (TODO P0-1b).** The recovery unit is `Type=oneshot` with `Restart=on-failure`; for a
  oneshot unit a death by SIGTERM is a failure, so it restarts (checked on spark1, systemd 255). Adding
  `RestartForceExitStatus=` would make systemd 255 refuse to load the unit, so the kit never sets it.
- **The shared store (TODO M-6).** `config.toml`, `trust.toml`, the kit's publisher profile (`PUBLISHER_FILE`:
  `lil-publisher.json` for the 2.65 bpw kits, `warmind-publisher.json` for WARMIND), `cores/` and `hf/` are
  shared by every kit. Outside an experiment, `install` is allowed only to the kit the production watchdog
  unit runs, or to any kit on a fresh cluster or after `window.sh disarm`; a timer merely stopped for the night,
  or a state that cannot be read, refuses. `window.sh store` prints a manifest on both nodes: the digests of
  `trust.toml`, `config.toml` and every `*-publisher.json` profile in the tree (so a kit also sees another kit's
  profile go),
  and the name, type, size and time of every entry under `cores/` and `hf/` (no content
  hashes: about 192 GiB per core). Compare manifests made by the same kit. `window.sh store check FILE` compares it with an earlier one. `window.sh probe`, with
  serving stopped, resolves both ranks' cores offline with this kit's binary and fails if the store
  changed. A binary window snapshots the store before it starts and checks it after every leg and after
  the recovery.

## Speed gate and tool-calling smoke (TODO P1-2, M-4)

- **Bench.** `window.sh bench` runs the AGENTS.md matrix: cold prefill 8K to 128K and decode of six kinds
  of text (prose, code, structured JSON, math, explanation and a code edit) at concurrency 1, 2, 4 and 8,
  three reps (eight at concurrency 1, so batch 1 has 48 sequences), a 512-token decode budget and DeepSeek's sampler (temperature 1.0, top_p 1.0). `--sampler glm`
  uses the older receipts' top_p 0.95 instead, and `--sampler both` runs each decode cell with both. Those two
  options and `--warmup basic|full` are the only ones `window.sh bench` passes on; the target, matrix, output
  and window label are the kit's. A full warm-up runs every prefill shape and speculative batch size once
  first. `BENCH_WIDE` (16) adds decode-only batches above the matrix, every rep (`--wide-concurrency`): they
  measure total throughput with every slot busy and appear only in a gate spec that names them, through the
  `aggregate` score (completion tokens per wall second) and an optional `min_gain_pct` (the lower bound must
  clear that gain); the matrix endpoints never score them. Each receipt names its window and the start of the server it measured (boot id and process start),
  so two receipts of one server can never count as two restarts. Each cell records the head's and the
  worker's GPU clocks, temperature, power (GPU rail only: nvidia-smi does not see the CPU, memory, network
  card or power supply, so energy claims need a wall meter), throttle reasons and MemAvailable; the requests
  that nobody in the bench sent (`flare_http_requests_total` moved by more than the cell's own requests); the
  run-local speculative counter deltas, acceptance length and draft acceptance rate; and the GPU time per
  speculative round.
- **Why these scores.** In window 1 (12-30) the same server never produced the same text twice, even with a
  fixed seed (most likely batching and the two-node reduction order changing the rounding), and acceptance follows the text:
  code answers ranged from 2.9 to 5.3. Scores averaged per cell and weighted to concurrency 1 rested on nine
  sequences and moved 2-3% between identical servers, more than a 3% margin can absorb. Scores that count every
  sequence, or pool every token, moved 0.5-1.3%.
- **Gate.** `tools/speed_gate.py` decides from receipts copied to the Mac. Before the first restart write and
  hash the spec (`speed_gate.py spec --out WINDOW/gate-spec.json`, record its sha256), then run the arms
  as A B B A, one restart per block, and `speed_gate.py verdict --spec ... --expect-sha256 SHA A1=... B1=...
  B2=... A2=...`. Four gated endpoints, each the mean over the pairs (A1, B1), (A2, B2) of log(B / A) of one
  block score:
  - **prefill**: weighted geometric mean over cells of prefill tok/s (concurrency 1 weighs most); margin 2%.
  - **decode**: geometric mean of every decode request's tok/s, each sequence once; margin 3%.
  - **decode_c1**: the same over the 48 concurrency-1 requests only; margin 3%. Live traffic is 95% batch 1,
    and in the all-sequence score batch 1 is a small share, so an 11% batch-1 loss could pass it alone.
  - **acceptance**: 1 + accepted / drafts summed over every decode cell (each draft-bearing request round once,
    AIPerf's token-weighted acceptance); margin 3%.

  **step_c1** (concurrency-1 verification rounds per client-visible decode second) is reported beside them, not
  gated: it tells a step-speed change from an acceptance change, but adaptive draft depth follows the text, so
  it is not a pure compute measure. Per-task and per-concurrency decode and acceptance are reported as effects
  only, with no bounds or verdict, because their noise is not calibrated.

  **Noise** is registered in the spec with its degrees of freedom: the block-to-block standard deviation of a
  score between restarts of the same recipe. prefill 1.1% (3 df; window 1 measured 0.48%); decode 0.6%,
  acceptance 1.3% and step 1.2% (7 df, pooled over five receipts of 12-26/27 and the four blocks of window 1);
  decode_c1 1.4%, a projection from 6-9 batch-1 sequences per block to 48. Window 1b calibrated the six-task
  bench against them (below). A calibration changes the registered noise only
  by a rule written before its blocks run. Window 1b's rule kept, per endpoint, the larger of the six-task value
  (four blocks, 3 degrees of freedom) and the current one, each with its own degrees of freedom; every six-task
  value came out smaller, so the values above stand. Because the interval also pools this session's spread, the
  carried-over values can give a narrower or a wider interval than the six-task values would, depending on that
  spread. The pair variance pools the registered value with this
  session's spread, and the one-sided 90% bounds use Student t with both sets of degrees of freedom. This is
  exact only when the session's noise equals the registered noise. **PASS** when the lower bound is above minus
  the margin, **REGRESSION** when the upper bound is below it, else **INCONCLUSIVE**, which blocks adoption. A
  measured effect at the margin can never pass. A session whose pairs disagree more than 3.5 times the
  registered spread is INCONCLUSIVE with a note to recalibrate (a fixed threshold: an unchanged arm crosses it
  about 1% of the time at 7 df and 4% at 3 df, two pairs).

  Simulated with two pairs (Gaussian block noise, the exact rule):

  | Endpoint | Unchanged arm passes, registered noise | at window 1's noise | True loss at the margin passes: noise as registered / 1.5x / 2x |
  |---|---|---|---|
  | prefill | 63% | 86% (0.48%) | 7% / 14% / 18% |
  | decode | 100% | 100% (0.52%) | 8% / 16% / 21% |
  | decode_c1 | 78% | not measured | 8% / 16% / 21% |
  | acceptance | 83% | 84% (1.24%) | 8% / 16% / 21% |

  All four together pass an unchanged arm about 40% of the time at the registered noise if their errors were
  independent (they share requests, so the real figure is open until calibrated), so a quiet
  arm is often INCONCLUSIVE at the registered noise. A session noisier than registered lets a true loss through more often, as the last column shows; that
  is why the noise is recalibrated on the frozen workload. `--inject decode=-0.03` scales arm B's score (a
  fraction between -1 and 1) to show that a measured loss at the margin fails. The block order is part of the
  spec and must match exactly: an INCONCLUSIVE arm is not adopted, and more blocks mean a new window with a new
  spec (register `ABBAABBA` up front for eight). The verdict refuses receipts that do not match the design: a
  cell, rep or request missing, a request without a prompt sha256, a request from outside the bench or a cell
  where that was not checked, speculative counters that are not whole counts or disagree with each other or
  with the recorded acceptance, a changed workload or prompt, a reordered, repeated, incomplete or extended
  block order, two receipts of one window or one server start, an old or malformed spec, or a spec whose sha256
  differs from the one recorded.
- **Tool-calling smoke.** `window.sh smoke --dsml-trials 20` adds, thinking off at temperature 1.0: a tool
  round trip through a tool result, a named `tool_choice` among two tools, `tool_choice: "required"` on a
  prompt that needs no tool, and a `json_schema` response that must validate, each required 20 of 20; parallel
  calls and one thinking-on trial of each are informational. Every call must name an offered tool with
  arguments that match its schema, and no reply may stop at the token limit. N must be 1 or more. Flare
  v0.7.11 renders a named choice like auto and answers a wrong or missing call with HTTP 500, and constrains
  `required` only with thinking off (#1137, fixed in v0.8.0 by #1164), so the named check may fail on a
  v0.7.11 arm.
- **Cold long-context ladder.** `ladder.py` sends one new prompt per length (default 128K, 256K, 384K and
  512K tokens) at batch 1 with a fresh nonce, so no cache can answer it, and records the time to first token.
  Every rung must report exactly its length and zero cached tokens; the ladder stops at the first failure.
  This is the path where a cold long prefill once tripped the 120 s graph deadline (Flare #1387, fixed in
  v0.8.0 by #1408), so run it on a v0.8.0 arm inside a window, with the client gate closed:
  `/usr/bin/python3 KIT/ladder.py --base http://127.0.0.1:8002 --tokenizer KIT/tokenizer.json --model NAME
  --out WINDOW/ladder.jsonl`.

## Session bench (TODO P0-8)

`window.sh sessions` (an open window, the client gate closed) runs `sessions.py` for about 25 minutes. Real requests carry
200-300K prompt tokens with 97% of them reused; the matrix above decodes from short prompts with no reuse. Parts:

- **warm:** sessions of 32K, 128K and 195K tokens, one cold turn and five warm ones with 4K new tokens each. Time to
  first token, reused tokens, and decode speed from the server's own token times.
- **stall:** a live stream while a cold 128K prompt is read: the pauses the stream sees.
- **fill:** sessions of about 128K until their prompts add up to 60, 100 and 140% of the cache size the server reports; at
  each level some earlier sessions come back. How much of them was still cached, and the snapshot evictions.

Replies in the history are fixed text, so every run and arm sends the same prompts. It empties the prefix cache
before each part and leaves it full. Each run uses a fresh `cache_salt`, so a disk store cannot turn a cold prompt into a hit.
Compare blocks on the Mac with `uv run tools/session_compare.py A1=... B1=... B2=... A2=...`: it prints the change next
to the spread between blocks of one arm. The rule that decides is written in the window's gate plan.

## Saved metrics (TODO P0-9)

Counters start at zero with the server and were lost at every stop. Now the health supervisor saves the plain-text
`/metrics` on every check (about 15 s) to `metrics-last.prom` in the window folder, and a compressed copy (about 8 KB) every
5 minutes under `metrics/`. It does so only after a healthy check, and a planned stop takes one more; a failure-driven
stop never waits for it. A failed scrape is not a health signal. Benches are marked with a copy on each side (a bench does
not start without the first), so
`uv run tools/traffic.py WINDOW_FOLDER...` can take them out and show what the real traffic looked like.
`identity.txt` now also keeps both ranks' cache plan and RoCE lines, because the rank logs are capped.

## Window checks (G1-G5)

G1 and G2 run at every start, G3 runs throughout, G4 runs on a manual `serve` (automatic starts skip the
bench), and G5 is judged at restore. A pass is evidence, not adoption: adoption follows the speed gate or an
owner decision.

| Check | Pass condition |
|---|---|
| G1 identity | both ranks run the pinned binary (exe sha256), each rank's argv equals `window.sh render` for its own core path, the core is the one downloaded at the pinned revision, and `/v1/models` lists the served name |
| G2 smoke | all required checks pass: model listed, `17*23 = 391`, a streamed answer with usage, a forced tool call with valid arguments. The reasoning check is recorded but does not gate |
| G3 memory | no watchdog breach on either node: available memory (MemAvailable as adjusted in Memory watchdog above) never under 5 GiB, never under 7 GiB for 2 samples in a row, swap growth at most 4 GiB, worker telemetry never older than 15 s; the lows are recorded |
| G4 speed smoke | the full matrix completes with zero request errors; every prefill is exact-length and cold (0 cached tokens). A prefill longer than the server allows is recorded as skipped; `bench.py` finishes the matrix and exits non-zero, so `serve` fails while the candidate keeps serving. Other request failures stop the bench |
| G5 restore | the candidate is confirmed gone on both nodes, both watchdogs and the dead-man timer are stopped, and no `restore-incomplete` marker exists (a marker kept after a successful retry records that the first pass failed) |

## History

- **Window 1 (2026-12-26, LIL core, Flare v0.7.11, 8 slots).** The model card's `--memory-limit -12G` left
  0.12 GiB for KV once a rank had loaded 102.25 GiB: a pool of 109,184 tokens, and the 128K prefill failed
  with HTTP 400. Flare's KV budget is `MemAvailable` minus the reserve minus about 1.13 GiB of later buffers
  (mostly the 1 GiB Engram cache), and this kit's `vm.min_free_kbytes` of 1 GiB widens the gap between free
  and available memory (14.62 GiB free, 13.25 GiB available at plan time).
- **Window 2 (2026-12-26).** `-12G` to `-10G`, the zero-swap reserve the WARMIND 1214 DGX Spark guide measured
  for disk-backed Engram on GB10: 2.49M KV tokens, no Flare-swapped requests, host swap-out within its
  baseline, lowest MemAvailable 8.7 GiB. Production from then on.
- **Waves A to D (2026-12-27 to 12-30).** Recovery transaction, memory watchdog, client gate, bounded disk and
  logs, the speed gate. Window 1b adopted the safety kit (ADOPT-OK). Window 2 of Wave D compared Flare v0.8.0
  with v0.7.11: tool calling fixed, speed INCONCLUSIVE (prefill -1.04%, bounds -2.51% to +0.46% against a
  -2% margin). The owner chose v0.8.0 after the first B block, outside the pre-registered rule.
- **Wave E (2026-12-31).** The WARMIND v4.2 core with 16 slots: 100.45 GiB loaded per rank (96.6 GiB model allocation), 3,990,400 KV tokens, 265 tok/s
  at 16 requests, DSML 20/20, the ladder to 512K, lowest MemAvailable 9.0 GiB. Adopted by owner decision
  after a cell-by-cell smoke against the v0.8.0 LIL blocks.

## Abort and rollback

- **Abort triggers:**
  - the dead-man timer (8 h, `DEADLINE_S`, or `fence <seconds>`), until `keep`;
  - the health supervisor, after `keep`;
  - a memory watchdog breach (G3 limits);
  - any failed step before `keep`;
  - a manual `window.sh abort <reason>`.

  Every abort is bound to its window label. An abort for a window that is already closed does
  nothing.
- **Memory breach:** the watchdog on the affected node kills its own rank at once, with no lock and
  no ssh. The head then queues the abort.
- **Restore** waits for the lock (it is never bypassed). It then:
  - stops the downloads and both ranks;
  - requires the candidate to be positively gone on both nodes. If that cannot be shown, it starts
    nothing, writes `restore-incomplete` and exits non-zero;
  - stops the watchdogs and releases the candidate file cache;
  - closes the window only when both watchdogs and the dead-man timer are confirmed stopped.

  Any problem writes `restore-incomplete` and exits non-zero. After that, no automatic abort
  (deadline, memory watchdog, supervisor, failed step) retries the restore. Only a manual
  `window.sh restore` does, or, with production armed, the watchdog's close (at most
  `AUTO_CLOSE_RETRIES` times per window, counted under the lock). This check runs under the lock.
- Rollback depends on whether the candidate was adopted. **Before adoption** (inside an experiment):
  `window.sh experiment end`, or the recovery (above), brings back the recorded known-good kit. **After
  adoption** the adopted kit is the one the watchdog starts, so a bare `window.sh restore` only stops it until
  the next check starts it again. To go back to the LIL core, open a new experiment with a prepared LIL kit
  (`kit/c2c1ffa13f5c`: v0.7.11, or `kit/4f20e9f9162b`: v0.8.0; both LIL `72eace01`, 8 slots), serve it and adopt it; or `disarm`, then run that
  kit's `window.sh arm` and `restore`. A core is resolved offline at automatic starts, so the rollback core
  must already be in `cores/` (the LIL core is). Removing `/home/nvidia/dsv41-flare` (about 192 GiB per node
  for one assembled core; 288 GiB of `hf/` plus `cores/` per node was measured with both the LIL and WARMIND
  cores, and a new download needs headroom on top) needs the owner's go.
- **Head reboot during a window:** with production armed, the watchdog closes the stale window and
  starts the recipe again. During an experiment, the boot-time recovery brings the known-good arm back.
  Without production armed and outside an experiment, nothing starts at boot; run `window.sh restore`
  to stop the worker's surviving rank, then start a new window.

## Known risks

- **Flare #1387:** when Engram tables are read from disk, a slow prefill could trip a hard-coded 120 s graph
  deadline, and the server exited. v0.8.0 (#1408, commit `b5b7df79`) renews that deadline while disk reads
  progress, up to a 600 s ceiling; a stall with no progress still ends at 120 s, and the tensor-parallel
  timeout stays 120 s. The v0.7.11 rollback arm keeps the old behaviour. The reporter used NFS; here the
  tables are on local NVMe. After `keep`, the health supervisor closes the window if a rank exits.
- **Flare #1137:** a forced `tool_choice` combined with thinking (fixed in v0.8.0 by #1164; still present on
  the v0.7.11 rollback arm). Flare serves DeepSeek V4.1 with thinking on by default, so the required smoke
  checks send `reasoning_effort: none`.
- **Unauthenticated rendezvous:** the two ranks meet on the private point-to-point fabric without a
  rendezvous token (TODO P1-10).
- **Rehearsals:** Wave A injected the recovery faults C1-C5 on the cluster (receipts
  `wave-a-20261227`). A reboot in the middle of an experiment is rehearsed in TODO P0-1b.
