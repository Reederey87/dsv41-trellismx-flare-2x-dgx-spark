# LIL 2.65 bpw control window (2x DGX Spark, Flare v0.7.11)

This window brings up the published `local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE`
GB10 core (gb10 branch, commit `72eace01`, deployment `gb10-tp2-cluster`). It runs on the prebuilt
Flare v0.7.11 release binary across both Sparks. The window measures the core, then puts GLM T back.
It is the control arm for the self-built TrellisMX v2 port (TODO W3-1 / W3-23). It is **not** a
production change: adoption is the owner's decision alone, made after the receipts.

## What runs where

| Item | Value |
|---|---|
| Runtime tree (both nodes) | `/home/nvidia/dsv41-flare` (owner `nvidia`; never the GLM tree `/home/nvidia/b12x-flare`) |
| Engine | official `flare-linux-arm64.tgz` from tag v0.7.11 (commit `bf94837e`); archive and extracted executable sha256 pinned in `window.conf` |
| Core | downloaded per rank with `flare download --rank N --tensor-parallel 2` at the pinned revision; each rank serves the cache entry its own download printed, with `--prestaged --tensor-parallel 2 --deployment gb10-tp2-cluster` (Flare's mode for independently acquired rank-local cores) |
| Trust | publisher profile pinned by sha256; signing key pinned by fingerprint; private `trust.toml` and `config.toml` under the runtime tree (`~/.config/flare` is never read or written) |
| Serving | rank 0 on the head, rank 1 on the worker, each given its own core path, loopback port 8002, rendezvous on the fabric at port 29810, `--memory-limit -12G --kv-cache-limit memory --embedding-table-storage disk --embedding-table-cache-size 1GiB --max-concurrency 8` (model card settings) |
| Units | every candidate unit is transient (`dsv41-lil-*`); rank and watchdog units have lifetime cap `RANK_MAX_S` (now `infinity`, see serve), downloads `DOWNLOAD_TIMEOUT_S`; each rank is bound (`BindsTo=`) to its own node's memory watchdog; GLM's owner unit stays enabled, so a head reboot returns to GLM |

## Procedure

1. Commit, then on the Mac run `windows/lil-gb10/stage.sh`. It copies exactly the committed files,
   plus the pinned tokenizer, to `/home/nvidia/dsv41-flare/kit/<commit>/` on the head. That folder is
   never overwritten.
2. No downtime: `window.sh install`, then `window.sh preflight`. Preflight checks, on both nodes:
   the pinned executable digest, kernel, driver, `vm.min_free_kbytes`, publisher and config, disk
   space, and that no stray candidate process, unit or open window label exists. It also checks
   that GLM is active, enabled and reports `/health` status `ok`, and the tokenizer digest. Any
   probe that fails to answer fails preflight.
3. The window, launched so a dropped ssh session cannot cut it:
   `systemd-run --user --collect --unit dsv41-lil-window /bin/bash <kit>/window.sh window`.
   It fences, downloads, starts, waits for ready, then runs identity, smoke and bench, and restores.
   Any failed step runs `abort`, which restores GLM T.
4. Receipts: `/home/nvidia/dsv41-flare/windows/<label>/` on the head (and the rank-1 and download
   logs on the worker). Copy them redacted into `receipts/` of the working folder.

Fence order, all under one lock: arm the dead-man timer, publish the window label, stop the GLM
healers (watchdog timer and service, tailscale proxy), then stop the GLM owner. Both GLM ranks
must be positively confirmed gone on both nodes. Any failure from the first stop onward restores
GLM at once.

## Keeping the candidate serving (`serve`)

Owner decision on 2026-12-26: the candidate stays on the cluster after it comes up, so work can
continue on the serving recipe. GLM T is not restored at the end. For that, run `window.sh serve`
in place of the rest of `window`, inside its own unit: `systemd-run --user --collect --unit
dsv41-lil-serve /bin/bash <kit>/window.sh serve`. It runs, in order:

1. wait for the downloads, start, wait for ready, identity, smoke;
2. `keep`: under the lock, confirm both ranks and both watchdogs are active, the API answers, and no
   abort or dead-man restore is running; then disarm the dead-man timer, check again, mark the window
   kept, and leave GLM stopped;
3. the speed smoke.

- **Failure handling.** A failure before `keep` still aborts and restores GLM. A benchmark failure
  after `keep` is only logged, so a working server is not torn down. A memory watchdog breach
  still kills the rank and restores GLM.
- **Lifetime.** Rank and watchdog units have no lifetime cap (`RANK_MAX_S=infinity`).
- **The window stays open.** `window.sh restore` returns GLM T at any time, through the same safe
  restore. A head reboot also returns GLM, as described below.
- **Gate.** G5 is not evaluated until that restore.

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
| G3 memory | no watchdog breach on either node (1 s samples): MemAvailable never under 4 GiB, never under 6 GiB for 2 samples in a row, swap growth at most 4 GiB, worker telemetry never missing for 15 s; the lows are recorded |
| G4 speed smoke | the full matrix completes with zero request errors; every prefill is exact-length and cold (0 cached tokens) |
| G5 restore | GLM T is back through its own unit with a new invocation (its own start smoke passes), `/health` status is `ok`, the proxy and watchdog timer are re-armed, and no `restore-incomplete` marker exists |

Result: **PASS** only if G1–G5 all pass. Otherwise **FAIL**, with the first failing gate named.

Informational only, never gating: comparison with the model card's figures (73.7 tok/s code decode
at C=1, 158 tok/s at C=8, 7.45K tok/s cold prefill) and with GLM T. A PASS is evidence; it is
not adoption.

## Abort and rollback

- **Abort triggers:**
  - the dead-man timer (8 h, `DEADLINE_S`, or `fence <seconds>`);
  - a memory watchdog breach (G3 limits);
  - any failed step;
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

  Any problem writes `restore-incomplete` and exits non-zero, and a person must look. A deadline
  abort that fails is not retried automatically.
- Nothing in the GLM tree, its units or its settings is edited. Rollback is therefore just the
  restore. Removing `/home/nvidia/dsv41-flare` (about 190 GiB per node) is a separate step that needs
  the owner's go.
- **Head reboot during a window:** GLM's owner starts at boot. The worker's candidate rank ends
  only if it exits on losing rank 0 (it has no lifetime cap, `RANK_MAX_S=infinity`). Until then GLM's own start can fail its memory gate and use up its restart budget,
  so after a head reboot a person runs `window.sh restore`. That confirms the candidate is gone on
  both nodes, then starts GLM and closes the window. The open window label also makes preflight
  refuse until then.

## Known risks

- **Flare #1387:** when Engram tables are read from disk, a slow prefill can trip a hard-coded 120 s
  graph deadline, and the server exits. The fix (#1408) is not in v0.7.11. The reporter used NFS;
  here the tables are on local NVMe. Under `window`, an exit fails G4 and triggers a restore. Under `serve`
  (after `keep`), it fails G4 without restoring GLM, so a person runs `window.sh restore`.
- **Flare #1137:** a forced `tool_choice` combined with thinking. Flare serves DeepSeek V4.1 with
  thinking on by default, so the required smoke checks send `reasoning_effort: none`.
- **Unauthenticated rendezvous:** like GLM T, the two ranks meet on the private point-to-point
  fabric without a rendezvous token.
- **Failure paths not rehearsed:** the restore paths are checked by review and unit tests, not by
  fault injection on the cluster. The first window runs attended.
