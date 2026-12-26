# Research sweep: TrellisMX v2 on 2x DGX Spark with Flare v0.7.11

Checked 2026-12-26.

Scope: wave 1 tasks W1-1 (issue sweep), W1-3 (version pin) and W1-4 (upstream watch).
Target: `brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-Flare` (TrellisMX v2,
procedural NPK 2.0, 2.445 bpw), built for 2x RTX PRO 6000 (GB202, sm_120a), ported to
2x GB10 (sm_121a, 48 SMs, 121 GiB unified memory each), TP=2 across hosts over RoCE,
Flare pinned at v0.7.11.

Method: read-only. GitHub states come from `gh api` on 2026-12-26. Code facts come from
the local clones. Web facts come from exa searches and the Hugging Face API. Nothing was
posted anywhere and no remote machine was touched.

Local clone heads used:

| Repo | Head |
|---|---|
| hyperflare-inference | `682c0947` (v0.7.11 + 18) |
| hyperflare-recipes (now named `hyperflare-blackwell-recipes` on GitHub) | `02f3c60f` |
| flashinfer (local-inference-lab) | `5c91d242` (#742) |
| TrellisMX-v2 | `92b831c` |
| vllm | `31f9bd03b1` |

## Plan-changing findings first

1. **The published TrellisMX v2 core is for Flare v0.7.8 and GB202 only.** The HF repo has
   two branches: `main` (card) and `gb202` (signed core, deployment `gb202-tp2`). There is
   no `gb10` branch. The NPK2 kernels are SM120 "Pure-CuTeDSL" code (`NPK2_COMPILE_VERSION=18`)
   that live only in the TrellisMX-v2 GitHub repo. We must re-export for GB10 ourselves.
2. **No NPK2 code is upstream.** No `npk2`, `utcvq2` or `procedural_npk2` code in Flare,
   recipes or vLLM. FlashInfer has only TrellisMX v1 (`procedural NPK`, P8). A FlashInfer
   test even asserts that `packed_decode_npk2_to_e4m3x8` does not exist. No open PR or issue
   mentions NPK2. The self-port stays our job.
3. **Recipes `main` is skewed against Flare v0.7.11 on RoCE.** Recipes #652 (merged
   2026-12-25, commit `5c31ca52`) moved the fused RoCE mHC norm to RoCE proxy ABI 16. Flare
   v0.7.11 ships ABI 15 (`ROCE_ABI_VERSION = 15`). Flare #1356 (ABI 16) is still open. On
   ABI 15 the fused path is switched off or fails to import. Fix PR recipes #743 is open.
   Pin recipes at `4f52e72b` (the commit just before `5c31ca52`; it already has #597, #659,
   #706) or at main plus #743.
4. **Flare v0.7.11 does not pin FlashInfer.** `pyproject.toml` tracks FlashInfer `main`
   by branch. Flare stopped tracking `uv.lock` in #943. A past DSV4.1 export failure (#1235)
   came from a bad FlashInfer window. We must pin an exact FlashInfer commit in our kit.
5. **FlashInfer #770 (merged 2026-12-25) may break GB10 exports.** It adds a buffer-overlap
   check in `paged_kv_write`. A GB10 report (recipes #750, another model) hit
   "mutable buffers k_cache and v_cache must not overlap" during graph warmup. DSV4.1 uses
   `paged_kv_write` through `window_staging`. Not confirmed for DSV4.1. Test it, or pin
   FlashInfer before `b22b8efe5`.
6. **Engram cannot sit in RAM on GB10.** The gb202 core loads 87.84 GiB per GPU and expects
   188.8 GiB of host-RAM Engram. On a 121 GiB Spark, Engram must be disk-backed. That puts
   Flare #1387 (120 s deadline, server exits) directly in our path. Keep Engram on local
   NVMe, never NAS. Open fix: Flare #1408.
7. **Recipes #515 is only half fixed.** Bug 2 (`selector_handles` guard) is fixed by Flare
   #1179, which landed after the tag (`f3483a0f`). Bug 1 (`experts.workspace_nbytes` not in
   the staged signature) is still open; fix PR recipes #516 is open, not merged. Staged
   compile on GB10 + RoCE + mixed-rate TrellisMX will hit both unless we carry them.
8. **GB10 TrellisMX v1 Flare cores exist and size the budget.** Community GB10 TP2 cores:
   2.35 bpw = 90.93 GiB per rank, 2.50 bpw = 95.67 GiB per rank, 2.65 bpw = 96.8 GiB per
   rank. All use disk Engram with a small row cache. TrellisMX v2 at 2.445 bpw should land
   near 2.35-2.50 v1. The 2.35 bpw core runs on stock Flare >= v0.7.5; the 2.50 bpw core
   states Flare >= v0.7.11 with RoCE ABI 15. These are good fallbacks and A/B references.
   The 2.50 bpw card lists a working GB10 TP2 TrellisMX export stack: Flare post-v0.7.11
   `a303b23f` + #1408 + #1416; FlashInfer `4c58f170` + #745, #671, #539, #603; recipes
   `50f7e6aa` + #656, #696. That is a known-good pin set to compare against ours. Note that
   it is not stock v0.7.11.

## Issue sweep (W1-1)

"In v0.7.11" means the fix is inside tag `v0.7.11` = `bf94837e`. "Post-tag" means it
landed on main after the tag. "Open" means no fix has landed.

### hyperflare-recipes

| # | Title (short) | State | Fix vs v0.7.11 | Impact on our 2x GB10 TP2 RoCE TrellisMX | Workaround |
|---|---|---|---|---|---|
| 515 | Staged compile: Dynamo GuardManager failures on non-megakernel TrellisMX / RoCE export (`experts.workspace_nbytes`, `selector_handles`) | open | Bug 2 fixed post-tag by Flare #1179 (`f3483a0f`). Bug 1 open; fix PR #516 open ("ready to merge" by bot, not merged). #625 closed in favour of #516. | Reported on exactly our setup. GB10 + RoCE disables the megakernel, so mixed-rate TrellisMX layers share one compiled stage and warmup fails. Blocks staged-compile export. | Carry #516 in recipes and cherry-pick #1179 in Flare, or export without `staged_compile`. |
| 743 | Restore ABI-15 RoCE fused mHC norm and scoped ScratchArena `reserve_sms` | open PR | Not merged. Its second half targets Flare #1481 (post-tag). | Recipes main after #652 assumes RoCE ABI 16. Our Flare is ABI 15. Without #743 the fused RoCE mHC norm is off or fails to import. | Pin recipes at `4f52e72b`, or main + #743. |
| 750 | `muse_glimmer` export on GB10: `GuardOnDataDependentSymNode` in b12x `paged_kv_write` fake | open | No fix. | Other model, same GB10 export path. Also reports FlashInfer #770 overlap check firing, and `cudaMemGetInfo` free dropping to 2.4 GiB after failed exports until reboot. | Reboot between failed export tries. Watch #770 (see findings). |
| 753 | Opt-in `--engram-quantization nvfp4` (-45.4% Engram storage) | open PR | Not merged. "Changes requested" by bot on 2026-12-26. Needs no Helios change. | Cuts Engram from 188.8 GiB to 103.0 GiB. Less disk I/O per prefill, so less #1387 risk. Measured on 2x GB10 TP2: mean KL 0.015 vs FP8, 20/20 recall. Full 1214 export + serve not yet run by the author. | Candidate for a later, separate arm. Not baseline. |

### hyperflare-inference (Flare)

| # | Title (short) | State | Fix vs v0.7.11 | Impact on us | Workaround |
|---|---|---|---|---|---|
| 1387 | GB10 TP2 DSV4.1: slow disk-Engram prefill trips the hardcoded 120 s graph deadline; server exits | open | Fix PR #1408 open (renews the deadline on completed disk-Engram reads). The 120 s `TIMEOUT` is a constant in `helios/src/execution/parallel/wire.rs`; no flag or env. | Direct hit. We must use disk Engram. A slow prefill kills both ranks. | Local NVMe only, never NAS. Keep prefill chunk modest. Consider NVFP4 Engram (#753) later. Watchdog must restart. |
| 1133 | TP2 pool on 110-SM Blackwell hangs on first DSpark round (376-block W4A8 persistent draft layer) | open | No fix. Related FlashInfer #553 (SM floors) merged 2026-12-16. | GB10 has 48 SMs, fewer than 110. Any persistent kernel that needs all blocks co-resident can deadlock. Wide speculative graphs are the risk. | Verify DSpark/MTP graphs on GB10 before wide budgets. Fall back to narrow verification (budget 1) if a hang shows. |
| 1232 | Multi-host prefix cache: eviction overflows the 64-frame backlog; server stops | open | Fix PR #1233 open ("ready to merge" by bot 2026-12-23). | Hits us if we use the disk prefix cache across two hosts and it fills. | Keep the disk prefix tier off, or size it far above use, until #1233 lands. |
| 1233 | fix(selene): bound eviction/expiry/retirement unlinks by shard backlog | open PR | Not merged. | The fix for #1232. | Candidate cherry-pick only with owner approval. |
| 1337 | Cores exported on 4 KiB-page hosts fail to load on 64 KiB-page kernels | open | Fix PRs #1340 and #1377 open. | Only if export host and serving host differ in page size. Our nodes run `7.0.0-1025-nvidia` (no `-64k` suffix), so likely 4 KiB on both. Not confirmed on the nodes. | Export and serve on the same kernel flavour. Check `getconf PAGESIZE` on both nodes during W2. |
| 1440 | No proactive snapshot reclamation; admission stalls for minutes when completed-session snapshots fill the KV pool | open | Partly addressed post-tag by #1486 (host-full VMM demotion + shared-KV eviction). The issue stays open. | Multi-session agent traffic will see long queue waits once the pool is full. | Lower max concurrency. Measure queue time in the smoke. |
| 1500 | TP-replicated MLA disk over-reservation, O(N²) spill stall, `poll_ranks` checks the deadline before polling | open | Fix PR #1503 open (selene part). The helios `poll_ranks` order bug has no PR found. | Reported on TP8 SM89. The `poll_ranks` order bug can turn any host stall into a false deadline error, which adds to #1387. Over-reservation applies if we use a disk prefix tier. | Keep the disk prefix tier off at first. |
| 1506 | NVMe budget metered against RAM records never written back; steady `Budget` refusals | open | No fix. | Only for `selene-manager` shared pools. We do not plan to run one. | None needed for baseline. |

### FlashInfer (local-inference-lab)

| # | Title (short) | State | Impact on us | Note |
|---|---|---|---|---|
| 745 | Unlock direct `MultiQueryHierarchicalMXFP4` indexer on SM121 | open PR | Faster small-Q DSA indexer on GB10. Builds on #740. | GB10 test run by the author: 259 passed, 2 failed. Not ready. |
| 746 | Wave-balanced H24 prefill Split-KV schedule for SM121 (48 SMs) | open PR | Prefill speed on GB10 MLA. | Bot says ready to merge. Candidate for a later arm. |
| 792 | Reject SMEM-overflowing 64-head topk-2048 FP8 fused indexer route on SM120/SM121 | open PR | Low. DSV4.1 indexer is 32 heads, topk 512 (`recipes deepseek41/config.py`). Only the DCP topk-2048 path is close. | Safety fix. Bot says ready to merge. |

### NVIDIA developer forum threads

| Thread | Found | What it is | Relevance |
|---|---|---|---|
| 391879 | yes (exa) | "DeepSeek-V4.1-Flash (552B MoE) on 2x DGX Spark (TP=2)". TensorFold + EXL3 stack with custom sm_121a kernels. Marked "Unlisted" on Dec 10. | Not Flare and not TrellisMX. Useful GB10 numbers: bandwidth wall about 55-68 tok/s prose at about 3 bpw; a shared-memory LUT test on GB10 fell to 55 GB/s. That warns against SMEM codebooks; NPK2 is zero-SMEM, which fits. |
| 392654 | yes (exa) | "DeepSeek-V4.1-Flash-1214 on 2x DGX Spark (CX7 RoCEv2) ... + 2.1 GiB kdump fix". TensorFold + EXL3 2.9 bpw. | Not Flare. Three portable tips: free 2.125 GiB by turning off kdump's crashkernel reserve; pin the RoCE busy-spin proxy to a 3.9 GHz Cortex-X925 core (CPUs 5-9, 15-19); a peer booting more than 120 s late tripped a 120 s RoCE timeout. Each needs its own owner-approved change. |

## Version pin (W1-3)

- **Confirmed:** tag `v0.7.11` resolves to `bf94837e48acaba844eea1718be6f32c2115d4c2`
  ("fix(flare-code,cli): discover Flare servers strictly via mDNS unless --url is passed
  (#1399)"). GitHub release published 2026-12-24 00:47 UTC.
- v0.7.11 already contains #1364 (grammar delivery for multi-rank TP and multi-host).
- v0.7.11 ships RoCE proxy ABI 15.
- v0.7.11 does not lock FlashInfer or recipes. Our kit must pin both.
- Main is 18 commits past the tag (head `682c0947`).

Stock v0.7.11 stays the baseline. Any cherry-pick is a separate owner-approved arm.

| Commit | PR | One line | Class |
|---|---|---|---|
| `4e6d6132` | #1389 | Removes old chat-template mark patches for Qwen/Step/Kimi cores. | irrelevant |
| `4df54f38` | #1406 | 3D mRoPE and MP4/NVDEC video for GLM layout. | irrelevant |
| `aca39b01` | #1390 | Shards forward compilation over idle local GPUs. Each Spark has one GPU, so no gain. | irrelevant |
| `93496a6f` | #1410 | Orbit: serving `--transfer-streams` no longer clamped to 1 by agent staging. | candidate cherry-pick (only if we use Orbit for multi-host launch) |
| `88b582b6` | #1398 | Orbit remote agent self-update. Large change, not needed. | risk (auto-update must stay off) |
| `bdf5b568` | #1409 | Release installers and host auto-update. | risk (auto-update must stay off) |
| `ec667095` | #1414 | flare-code client features. | irrelevant |
| `a303b23f` | #1421 | Registers CUDA prepared weight views; makes the importer picklable for `ignition rebuild` and TP rank groups. | candidate cherry-pick (export only, if we use `rebuild`) |
| `e534aab8` | #1420 | Intel WAITPKG gate. x86 only. | irrelevant |
| `749991ba` | #1441 | Floors bad prefill cost predictions in the scheduler. | candidate cherry-pick |
| `963edd24` | #1481 | Per-kernel SM portability metadata; scoped ScratchArena `reserve_sms` so prefill reservations stop leaking into decode MoE plans. Changes the core proto. | candidate cherry-pick, but risk: recipes main needs #743 to match it; export and serve must agree |
| `cafcc1d2` | #1427 | Orders allocation copies with replay and worker start (fixes a stale-read race and a hang). | candidate cherry-pick |
| `a2fba169` | #1422 | mTLS and bearer token for selene-manager listeners. | irrelevant |
| `f3483a0f` | #1179 | Treats `*_handles[i]` lists as unbacked AOT sources. Fixes recipes #515 bug 2. | candidate cherry-pick (needed for staged compile export) |
| `3b27f0db` | #1493 | Bounces narrow strided uploads through a GPU buffer. On unified memory some widths regress until #1502. | risk alone; take only with #1502 |
| `6b10da9d` | #1482 | Zero-copy GPU prefix-cache split; fixes Selene compaction. Better prefix reuse. | candidate cherry-pick (large, touches prefix cache; test hard) |
| `8bd45f9d` | #1502 | Gates the bounce to dense slow narrow widths on unified memory. Measured on GB10. | candidate cherry-pick (pair with #1493) |
| `682c0947` | #1486 | Fixes host-full VMM demotion starvation and shared-KV eviction (#1440). | candidate cherry-pick |

Note: the TrellisMX v2 GB202 core was built and qualified on Flare v0.7.8, not v0.7.11.
Our GB10 export on v0.7.11 is a new combination with no upstream receipt.

## Upstream watch (W1-4)

Window: issues and PRs opened or updated 2026-12-12 to 2026-12-26. Counts from GitHub
search: Flare 669 items, recipes 509, FlashInfer 469, TrellisMX-v2 0. Only the ones that
matter for us are listed.

### State of the named items

| Item | State | Note |
|---|---|---|
| recipes #753 (NVFP4 Engram) | open | Changes requested 2026-12-26. |
| recipes #743 | open | Validated on GB10 against Flare main `682c0947` and FlashInfer `5c91d242`. |
| recipes #750 | open issue | Reporter abandoned the GB10 export. |
| FlashInfer #745 | open | 2 test failures on GB10. |
| FlashInfer #746 | open | Bot: ready to merge. |
| FlashInfer #792 | open | Bot: ready to merge. |
| recipes #597 | merged 2026-12-22 | Releases checkpoint and TrellisMX page cache; tighter TP2 integrated budgets. In clone. |
| recipes #659 | merged 2026-12-25 | Split-SWA H24 and TP3 fused feedback on SM121. In clone. |
| FlashInfer #640 | merged 2026-12-20 | Reverted SM120 persistent megakernels (later re-added for SM120 by #734). |
| FlashInfer #672 | merged 2026-12-22 | Public `get_active_sm_count` / `limit_active_sm_count`. |
| FlashInfer #739 | merged 2026-12-24 | SM-relative DSV4 short-gather rules (no 48-SM hardcode). |
| FlashInfer #740 | merged 2026-12-24 | Caps SM121 streaming MXFP4 indexer CTAs per row. |
| FlashInfer #742 | merged 2026-12-25 | Active SM count and device ordinal in NVFP4/MXFP6 quantizers. This is FlashInfer main head. |

### Potential improvements (later arms, not baseline)

| Repo | # | State | What |
|---|---|---|---|
| Flare | 1408 | open | Renews the 120 s deadline on disk-Engram progress (fixes #1387). |
| Flare | 1351 | open | Keeps Engram disk-lane threads parked between gathers. |
| Flare | 1293 | open | Parks Engram readers with WFE on aarch64. |
| Flare | 1250 | open | Sizes Engram prefetch queues per selected graph. |
| Flare | 1353, 1304, 1308, 1306 | open | Integrated-GPU headroom and memory work (compile headroom, pageable intake for small disk cache, bounded preload). |
| Flare | 1130 | open | Resize live VMM KV capacity without losing warm prefixes. |
| Flare | 1233, 1503 | open | Prefix-store eviction and reservation fixes. |
| Flare | 1292 | open | RoCE wall-clock timeouts that report peer and HCA errors. |
| recipes | 753 | open | NVFP4 Engram tables. |
| recipes | 648 | open | Zero-DMA SM-P2P all-gather for offloaded prefill Engram. |
| recipes | 656 | open | Splits decode layer-1 Engram stage across layer 0. |
| recipes | 547 | open | Tight-VRAM export caps, dormant-layer hibernation, TrellisMX DUO layouts. |
| recipes | 457 | open issue | Opt-in mixed prefill + speculative decode on GB10 (TP4 today). |
| FlashInfer | 746, 745 | open | SM121 MLA prefill schedule and indexer route. |

### Potential regressions and risks

| Repo | # | State | Why it matters |
|---|---|---|---|
| recipes | 652 | merged 2026-12-25 | ABI-16 RoCE kernel against ABI-15 Flare. See finding 3. |
| FlashInfer | 770 | merged 2026-12-25 | New overlap check in `paged_kv_write`. See finding 5. |
| Flare | 1493 | merged post-tag | Regresses some unified-memory upload widths unless #1502 is also present. |
| Flare | 1356 | open | RoCE ABI 16. If merged, it changes the proxy ABI again; exported cores and recipes must match. |
| Flare | 1287 | open issue | TP4 GB10: RoCE collective timeout after 25 h, no fabric errors. Long-run soak risk. |
| Flare | 1134 | open issue | TP4 GB10 prefill stall; FlashInfer #540 fixed one cause. Keep FlashInfer at or after #540. |
| Flare | 1262 | open issue | GB10 core that needs all 48 SMs cannot start the GPU KV codec. Fixes #1267/#1269 merged before the tag. |
| Flare | 153 | open issue | GB10 TP3: a speculative round costs 1.4-2x a plain round. Expect weak MTP gains. |
| recipes | 337 | open issue | GB10 TP4 B12X autotune aborts on undeclared MoE programs at 8K/16K prefill. |
| Flare | 1235 | closed 2026-12-19 | DSV4.1-1214 export failed from a bad FlashInfer window. Lesson: pin FlashInfer. |

### Not NPK2, but close: BVT v3.2 / v3.3

Open PRs FlashInfer #744, #767, #787 and recipes #700, #730 add "Pure-CuTeDSL" BVT v3.2/v3.3
routed-MoE kernels wired into the TrellisMX P8 path. They are SM120-only and a different
codec family. #787 adds a dynamic SM grid and `reserve_sms`, which is the kind of change
our NPK2 GB10 port also needs. Worth reading as a porting pattern, not as a dependency.

## Upstream NPK2 status

- Grep of the clones for `npk2`, `utcvq2`, `procedural_npk2`, `procedural_utcvq2`,
  `TrellisMX v2`:
  - Flare: none.
  - recipes: none (also none in commit history).
  - vLLM: none.
  - FlashInfer: no NPK2 code. Hits are TrellisMX v1 `PROCEDURAL_NPK` (added in #69 and
    #222, 2026-12-06/07), a test that asserts `npk_decode` has no
    `packed_decode_npk2_to_e4m3x8`, and an unrelated base64 blob in a golden JSON.
- GitHub search for `npk2` / `utcvq2` / "TrellisMX v2" in the three repos: no PR or issue
  about NPK2.
- TrellisMX-v2 repo: one branch (`main`, `92b831c`, 2026-12-25), no issues, no PRs. It holds
  the codec spec (`spec/npk2_lock.json`), SM120 kernels (`kernels_sm120/`), and integration
  drafts (`flare_integration/`: FlashInfer adapter, recipe wiring, 2-layer AOT preflight).
  The preflight and tests define a GB10 device spec (12.1, 48 SMs) only to check that SM120
  and SM121 cache keys differ. There is no SM121 kernel.
- HF author branches:
  - `brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-Flare`: `main`, `gb202`. No `gb10`.
  - `brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2`: `main` only.
  - Other DSV4.1 repos by the same author (`...-LocalSpark-FLARE`, `...-CSF-Flare`): `main`
    and `gb202`. No `gb10`.
- Related GB10 cores from others (TrellisMX v1, not v2):
  `local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE` has a `gb10` branch;
  `allenc87/DeepSeek-V4.1-Flash-1214-TrellisMX-2.35bpw-FLARE-GB10` and
  `allenc87/DeepSeek-V4.1-Flash-1214-TrellisMX-2.50bpw-FLARE-GB10-TP2` are GB10 TP2 cores.

## vLLM notes

vLLM is not the serving path here. Recent items worth knowing (2026-12-12 to 2026-12-26):

- Merged on `vllm/models/deepseek_v4*` / `deepseek_v41`: mostly ROCm and SM90/SM100 work.
  Two touch CUDA paths: #76311 (size compressor tail gathers by active segments, PCP) and
  #74939 (fast-start pre-processed weight loading fix). #72901 sized the SM120 FlashInfer
  split-K decode workspace. Nothing GB10-specific merged.
- No commits in the window on the DeepSeek V4/V4.1 tool or reasoning parser files.
- Open parser PRs to watch for client behaviour: #77958 (self-closing DSML invoke tags),
  #73873 (orphan DSML tool markup in V4.1), #59585 (keep DSML tool args valid JSON),
  #68503 (do not end reasoning on a quoted think token), #50753 (unterminated reasoning as
  content for deepseek_v4).
- Open spec-decode PRs: #77326 (adaptive verification in the specialized decode),
  #67436 (DSpark adaptive verification in the inverse-CDF sampler), #64033 (DSpark top-k
  Markov walk in one kernel).
- Open, relevant to integrated GPUs: #67097 (map safetensors read-only on integrated GPUs),
  #62238 (Engram disk offload for memory-limited nodes).

## Sources

GitHub (read with `gh`):

- https://github.com/local-inference-lab/hyperflare-recipes/issues/515
- https://github.com/local-inference-lab/hyperflare-recipes/pull/516
- https://github.com/local-inference-lab/hyperflare-recipes/pull/625
- https://github.com/local-inference-lab/hyperflare-recipes/pull/743
- https://github.com/local-inference-lab/hyperflare-recipes/issues/750
- https://github.com/local-inference-lab/hyperflare-recipes/pull/753
- https://github.com/local-inference-lab/hyperflare-recipes/pull/652
- https://github.com/local-inference-lab/hyperflare-recipes/pull/597
- https://github.com/local-inference-lab/hyperflare-recipes/pull/659
- https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.7.11
- https://github.com/NVIDIA/hyperflare-inference/issues/1387
- https://github.com/NVIDIA/hyperflare-inference/pull/1408
- https://github.com/NVIDIA/hyperflare-inference/issues/1133
- https://github.com/NVIDIA/hyperflare-inference/issues/1232
- https://github.com/NVIDIA/hyperflare-inference/pull/1233
- https://github.com/NVIDIA/hyperflare-inference/issues/1337
- https://github.com/NVIDIA/hyperflare-inference/pull/1340
- https://github.com/NVIDIA/hyperflare-inference/pull/1377
- https://github.com/NVIDIA/hyperflare-inference/issues/1440
- https://github.com/NVIDIA/hyperflare-inference/issues/1500
- https://github.com/NVIDIA/hyperflare-inference/pull/1503
- https://github.com/NVIDIA/hyperflare-inference/issues/1506
- https://github.com/NVIDIA/hyperflare-inference/pull/1356
- https://github.com/NVIDIA/hyperflare-inference/pull/1179
- https://github.com/NVIDIA/hyperflare-inference/pull/1481
- https://github.com/NVIDIA/hyperflare-inference/pull/1482
- https://github.com/NVIDIA/hyperflare-inference/pull/1486
- https://github.com/NVIDIA/hyperflare-inference/pull/1493
- https://github.com/NVIDIA/hyperflare-inference/pull/1502
- https://github.com/NVIDIA/hyperflare-inference/issues/1235
- https://github.com/NVIDIA/hyperflare-inference/issues/1262
- https://github.com/local-inference-lab/flashinfer/pull/745
- https://github.com/local-inference-lab/flashinfer/pull/746
- https://github.com/local-inference-lab/flashinfer/pull/792
- https://github.com/local-inference-lab/flashinfer/pull/770
- https://github.com/local-inference-lab/flashinfer/pull/640
- https://github.com/local-inference-lab/flashinfer/pull/672
- https://github.com/local-inference-lab/flashinfer/pull/739
- https://github.com/local-inference-lab/flashinfer/pull/740
- https://github.com/local-inference-lab/flashinfer/pull/742
- https://github.com/brandonmmusic-max/TrellisMX-v2

Web (exa) and Hugging Face API:

- https://forums.developer.nvidia.com/t/deepseek-v4-1-flash-552b-moe-on-2x-dgx-spark-tp-2-164-1-tok-s-c1-code-83-96-tok-s-prose-282-tok-s-c8-apache-2-0-sm-121a-kernels-paper/391879
- https://forums.developer.nvidia.com/t/deepseek-v4-1-flash-1214-on-2x-dgx-spark-cx7-rocev2-120-5-tok-s-code-216-8-tok-s-copy-edit-3-182-tok-s-prefill-1m-ctx-2-1-gib-kdump-fix/392654
- https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-Flare
- https://huggingface.co/api/models/brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-Flare/refs
- https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE
- https://huggingface.co/allenc87/DeepSeek-V4.1-Flash-1214-TrellisMX-2.35bpw-FLARE-GB10
- https://huggingface.co/allenc87/DeepSeek-V4.1-Flash-1214-TrellisMX-2.50bpw-FLARE-GB10-TP2
  (found by exa through a mirror page; card re-read on HF directly)
