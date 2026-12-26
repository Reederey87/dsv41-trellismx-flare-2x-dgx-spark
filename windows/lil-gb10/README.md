# LIL 2.65 bpw control window (2x DGX Spark, Flare v0.7.11)

This window brings up the published `local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE`
GB10 core (gb10 branch, commit `72eace01`, deployment `gb10-tp2-cluster`). It runs on the prebuilt
Flare v0.7.11 release binary across both Sparks. The window measures the core. By owner decision
(2026-12-26) the candidate then keeps serving, and GLM T comes back only through `window.sh restore`
or an automatic restore when the candidate fails.
It is the control arm for the self-built TrellisMX v2 port (TODO W3-1 / W3-23). It is **not** a
production change: adoption is the owner's decision alone, made after the receipts.

## No-GLM mode (owner decision, 2026-12-26)

The owner's instruction: the cluster serves DeepSeek, and GLM is not loaded in any case. So
`window.conf` sets `GLM_RETURN=0`. In that mode, wherever this README says "restores GLM T" or "returns
GLM", read "stops the candidate and closes the window". This covers every case: an abort, a watchdog
breach, the supervisor, the dead-man timer, a manual `window.sh restore`, and the end of a
`window.sh window` run. GLM is never started, and the
cluster is left empty until a person starts the next window. Preflight skips its GLM health
checks, fence does not record a GLM invocation, and G5 does not apply. The window closes only once
the candidate, both watchdogs and the dead-man timer are confirmed stopped; otherwise it records
`restore-incomplete` and stays open for a person.

On the head, GLM's owner unit, watchdog timer and proxy are also disabled, and masked in
`~/.config/systemd/user.control`. So even an older kit, or a reboot, cannot start GLM. The undo is
in the workspace STATUS.md. `GLM_RETURN=1` restores the original behaviour. It works only
after the owner has lifted the mask and re-enabled GLM per that undo, because its preflight
requires GLM enabled, active and healthy.

Window 2 (`lil-20261226T192228Z`) was started by kit `eca01c4`, from before this mode. Its memory
watchdogs still call that kit's abort. A breach there stops DeepSeek, fails to start the masked GLM,
and leaves `restore-incomplete`. Close it with `<new kit>/window.sh restore`.

## What runs where

| Item | Value |
|---|---|
| Runtime tree (both nodes) | `/home/nvidia/dsv41-flare` (owner `nvidia`; never the GLM tree `/home/nvidia/b12x-flare`) |
| Engine | official `flare-linux-arm64.tgz` from tag v0.7.11 (commit `bf94837e`); archive and extracted executable sha256 pinned in `window.conf` |
| Core | downloaded per rank with `flare download --rank N --tensor-parallel 2` at the pinned revision; each rank serves the cache entry its own download printed, with `--prestaged --tensor-parallel 2 --deployment gb10-tp2-cluster` (Flare's mode for independently acquired rank-local cores) |
| Trust | publisher profile pinned by sha256; signing key pinned by fingerprint; private `trust.toml` and `config.toml` under the runtime tree (`~/.config/flare` is never read or written) |
| Serving | rank 0 on the head, rank 1 on the worker, each given its own core path, loopback port 8002, rendezvous on the fabric at port 29810, `--memory-limit -10G` (window 2; the model card's `-12G` in window 1) `--kv-cache-limit memory --embedding-table-storage disk --embedding-table-cache-size 1GiB --max-concurrency 8` (model card settings) |
| Units | every candidate unit is transient (`dsv41-lil-*`); rank and watchdog units have lifetime cap `RANK_MAX_S` (now `infinity`, see serve), downloads `DOWNLOAD_TIMEOUT_S`; each rank is bound (`BindsTo=`) to its own node's memory watchdog; GLM's owner unit stays enabled, so a head reboot starts GLM (see the reboot note) |

## Procedure

1. Commit, then on the Mac run `windows/lil-gb10/stage.sh`. It copies exactly the committed files,
   plus the pinned tokenizer, to `/home/nvidia/dsv41-flare/kit/<commit>/` on the head. That folder is
   never overwritten.
2. No downtime: `window.sh install`, then `window.sh preflight`. Preflight checks, on both nodes:
   the pinned executable digest, kernel, driver, `vm.min_free_kbytes`, publisher and config, disk
   space, and that no stray candidate process, unit or open window label exists. It also checks
   that GLM is active, enabled and reports `/health` status `ok`, and the tokenizer digest. Any
   probe that fails to answer fails preflight.
3. The window, in one unit so a dropped ssh session cannot cut it:
   `systemd-run --user --collect --unit dsv41-lil-serve /bin/bash <kit>/window.sh serve`.
   With no open window, `serve` fences and starts the downloads itself, then runs the rest (see
   below). Any failure before `keep` runs `abort`, which restores GLM T.
   - The separate `fence` and `download` commands are for attended work only: if `download` fails
     on its own, nothing restores GLM until a person runs `window.sh abort` (or the dead-man timer).
   - The older measure-and-restore form, `window.sh window` in unit `dsv41-lil-window`, does all of
     this and then restores GLM T at the end. It is kept only for a window that must end in GLM.
4. Receipts: `/home/nvidia/dsv41-flare/windows/<label>/` on the head (and the rank-1 and download
   logs on the worker). Copy them redacted into `receipts/` of the working folder.

Fence order, all under one lock: arm the dead-man timer, publish the window label, stop the GLM
healers (watchdog timer and service, tailscale proxy), then stop the GLM owner. Both GLM ranks
must be positively confirmed gone on both nodes. Any failure from the first stop onward restores
GLM at once.

## Keeping the candidate serving (`serve`)

Owner decision on 2026-12-26: the candidate stays on the cluster after it comes up, so work can
continue on the serving recipe. GLM T is not restored at the end. `window.sh serve` runs, in order:

1. wait for the downloads, start, wait for ready, identity, smoke;
2. `keep`, under the lock:
   - it requires a smoke run that passed for this start;
   - it starts the health supervisor (unit `dsv41-lil-supervise`);
   - it confirms that both ranks, both watchdogs and the supervisor are active, that candidate
     `/health` reports `ok` (parsed as JSON), that GLM is confirmed stopped, and that no abort or
     dead-man restore is running.

   It then marks `keeping`, disarms the dead-man timer, checks again, and marks the window `kept`;
3. the speed smoke (G4).

- **After keep, the health supervisor replaces the dead-man timer.** About every 15 s it checks
  three things: candidate `/health` (`ok` or `sleeping`), whether the head watchdog's receipt is
  still advancing, and both rank units (the worker probe is capped at 25 s). The local checks run
  first, so a hung worker probe cannot hide them. It restores GLM T in any of four cases:
  - a rank or the head watchdog is down for 2 checks;
  - `/health` fails for 8 checks in a row, which takes about 2-3 minutes depending on how quickly
    each probe fails (each failure is logged);
  - a `keep` stopped after disarming the timer, with nobody holding the lock;
  - a restore stopped part-way, shown by an `aborting` marker with nobody holding the lock for 3
    checks.

  A restore on record as incomplete is never retried; it waits for a person. The supervisor
  exits when the window closes, and after one restore attempt (it never loops on a failed one).
  A restore started elsewhere also stops it.
- **Failure handling.** A failure before `keep` aborts and restores GLM. A benchmark failure after
  `keep` is only logged; if the server really died, the supervisor restores GLM. A memory watchdog
  breach still kills the rank and restores GLM.
- **Lifetime.** Rank and watchdog units have no lifetime cap (`RANK_MAX_S=infinity`).
- **A kept window refuses** `serve`, `start` and `download`, so they cannot tear down the serving
  candidate. To measure again, run `window.sh bench`.
- **The window stays open.** `window.sh restore` returns GLM T at any time, through the same safe
  restore. A head reboot needs that restore by hand (see below).
- **Gate.** `kept` means G1-G3 passed. G4 is complete only when a full bench receipt exists. G5
  stays pending until the restore.

## Pre-registered gate (written before the first window)

- **Independent variable:** what serves on the cluster during the window. It is the LIL 2.65 bpw
  core on prebuilt Flare v0.7.11, measured against the existing GLM T receipts.
- **Frozen:**
  - every value in `window.conf`: binary, core revision, publisher, argv, ports, limits;
  - the speed-smoke arguments, which are those of the GLM T receipts: seed 20261115, the same prompt
    builder, decode budget 200, 3 reps, prefill 8k/16k/32k/64k/128k, concurrency 1/2/4/8.

| Gate | Pass condition |
|---|---|
| G1 identity | both ranks run the pinned binary (exe sha256); rank 0 serves the core downloaded at revision `72eace01`; the argv equals `window.sh render` |
| G2 smoke | all required checks pass: model listed, `17*23 = 391`, a streamed answer with usage, a forced tool call with valid arguments. The reasoning check is recorded but does not gate |
| G3 memory | no watchdog breach on either node (1 s samples): MemAvailable never under 4 GiB, never under 6 GiB for 2 samples in a row (window `lil-20261226T174641Z`; later starts use 5 and 7 GiB), swap growth at most 4 GiB, worker telemetry never missing for 15 s; the lows are recorded |
| G4 speed smoke | the full matrix completes with zero request errors; every prefill is exact-length and cold (0 cached tokens) |
| G5 restore | GLM T is back through its own unit with a new invocation (its own start smoke passes), `/health` status is `ok`, the proxy and watchdog timer are re-armed, and no `restore-incomplete` marker exists |

Result: **PASS** only if G1–G5 all pass. Otherwise **FAIL**, with the first failing gate named.

Informational only, never gating: comparison with the model card's figures (73.7 tok/s code decode
at C=1, 158 tok/s at C=8, 7.45K tok/s cold prefill) and with GLM T. A PASS is evidence; it is
not adoption.

## Window 2: the memory reserve (pre-registered 2026-12-26, before the restart)

Window 1 (`lil-20261226T174641Z`) used the model card's `--memory-limit -12G`. With 8 slots a rank
loads 102.25 GiB, so Flare had 0.12 GiB left for KV: a pool of 109,184 tokens for the whole server
(`max_model_len` 109,184). The 128K prefill then failed with HTTP 400. The window passed G1 and G2
and was kept. Its bench receipt holds the C=1 prefill rows for 8K to 64K only.

- **Independent variable:** `--memory-limit -12G` → `-10G`. That is the zero-swap reserve measured
  for the 1214 build with disk-backed Engram on GB10 (WARMIND 1214 DGX Spark guide). GLM T runs at
  `-4G` on these nodes, but it has no Engram row cache.
- **Frozen:** binary v0.7.11, core `72eace01` `gb10-tp2-cluster`, `--max-concurrency 8`, the
  Engram settings (disk, 1 GiB row cache), ports, and everything else in `window.conf`.
- **Gate:**
  - the KV pool is at least 1,049,600 tokens, enough to hold all eight 128K prompts at once
    (8 × (131,072 + 1), rounded up to 128-token pages);
  - G1-G3, with the watchdogs at 5 and 7 GiB;
  - swap-out stays flat on both nodes over the whole run (`pswpout` delta under 256 pages, and
    `flare_swapped_requests` 0);
  - G4: the full speed-smoke matrix, every length at every concurrency, with no rows skipped.
    `bench.py` exits non-zero when any row was skipped.
- **Rollback:** `MEMORY_LIMIT=-12G` (window 1), or `window.sh restore` for GLM T.
- **Order:** `window.sh restore` closes window 1, returns GLM T and records G5 for window 1. Then
  `serve` opens window 2: fence, download (from cache), start, identity, smoke, keep, bench.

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
- **Restore** waits for the lock (it is never bypassed) and stops the window unit. It then:
  - stops the downloads and both ranks;
  - requires the candidate to be positively gone on both nodes. If that cannot be shown, it starts
    nothing, writes `restore-incomplete` and exits non-zero;
  - stops the watchdogs and releases the candidate file cache;
  - starts `b12x-flare-production.service` and lets that unit's own restart policy run. It does not
    reset its failure counters;
  - starts the proxy and the watchdog timer only once GLM is active;
  - checks `/health` status `ok` and a new GLM invocation.

  Any problem writes `restore-incomplete` and exits non-zero, and a person must look. After that,
  no automatic abort (deadline, watchdog, supervisor, failed step) retries the restore; only a
  manual `window.sh restore` does. This check runs under the lock.
- Nothing in the GLM tree, its units or its settings is edited. Rollback is therefore just the
  restore. Removing `/home/nvidia/dsv41-flare` (about 382 GiB per node at peak: the 191 GiB transfer cache
  plus the 191 GiB assembled core) is a separate step that needs
  the owner's go.
- **Head reboot during a window:** with `GLM_RETURN=0`, GLM stays masked, so nothing starts at
  boot; run `window.sh restore` to stop the worker's surviving rank, then start a new window. With
  `GLM_RETURN=1`: GLM's owner starts at boot. The supervisor and the head's rank are gone. The worker's
  candidate rank ends only if it exits on losing rank 0 (it has no lifetime cap,
  `RANK_MAX_S=infinity`). Until then GLM's own start can fail its memory gate and use up its restart budget,
  so after a head reboot a person runs `window.sh restore`. That confirms the candidate is gone on
  both nodes, then starts GLM and closes the window. The open window label also makes preflight
  refuse until then.

## Known risks

- **Flare #1387:** when Engram tables are read from disk, a slow prefill can trip a hard-coded 120 s
  graph deadline, and the server exits. The fix (#1408) is not in v0.7.11. The reporter used NFS;
  here the tables are on local NVMe. Under `window`, an exit fails G4 and triggers a restore. Under `serve`
  (after `keep`), it fails G4 and the health supervisor restores GLM T.
- **Flare #1137:** a forced `tool_choice` combined with thinking. Flare serves DeepSeek V4.1 with
  thinking on by default, so the required smoke checks send `reasoning_effort: none`.
- **Unauthenticated rendezvous:** like GLM T, the two ranks meet on the private point-to-point
  fabric without a rendezvous token.
- **Failure paths not rehearsed:** the restore paths are checked by review and unit tests, not by
  fault injection on the cluster. The first window runs attended.
