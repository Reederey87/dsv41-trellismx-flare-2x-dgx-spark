# DeepSeek-V4.1-Flash-1214 on 2x DGX Spark (Flare)

A kit to serve DeepSeek-V4.1-Flash-1214 on two NVIDIA DGX Spark (GB10) machines with the NVIDIA
Hyperflare (Flare) v0.7.11 engine. It has two parts:

- **A production recipe that runs today:** Local Inference Lab's 2.65 bpw TrellisMX package with
  QAD, served by `windows/lil-gb10/`. Start here.
- **A port in progress:** the 2.445 bpw TrellisMX v2 build, rebuilt for GB10.

## Why this recipe for two DGX Sparks

If you own two DGX Sparks and want DeepSeek-V4.1-Flash-1214 on them today, this is the recipe to
deploy: the `windows/lil-gb10/` kit serving Local Inference Lab's
[`DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE)
package (`gb10` branch, deployment `gb10-tp2-cluster`) on NVIDIA's official Flare v0.7.11 engine. It
runs in production on our own pair. The self-built TrellisMX v2 port described further down is still
in progress.

### Why this quant

- **Its model weights fit across two Sparks.** Flare loads 96.8 GiB of weights per node (98.3 GiB of
  model allocation on our nodes), and the publisher reports all routed experts resident, none
  offloaded. Only the Engram tables stay on NVMe, read through a 1 GiB row cache. That still leaves a
  2.49 million token KV cache, 1 million tokens per request, and about 9 GiB of available memory per
  node under load.
- **It is trained to recover the quantization loss (QAD).** Quantization-aware distillation trains the
  quantized model to reproduce a reference model's output distribution, so it recovers accuracy that
  quantization alone (post-training quantization, PTQ) loses. NVIDIA's Model Optimizer guide names it
  the recommended way to recover accuracy after aggressive quantization. Local Inference Lab reports
  268 million tokens of two-wave QAD for this package, with the native 1214 model as the reference,
  tuning the expert scales, the dense and attention carriers, the routers, the indexers and the
  Engram projections. The EXL3, GGUF and Basalt builds compared on the model card are PTQ only.
- **It spends bits where they matter.** The 15,360 routed experts are not all quantized the same way:
  each expert gets 2, 2.5, 3 or 4 bits by its measured sensitivity (2.65 bits per weight on average),
  and no expert is pruned. Attention, shared experts, embeddings, the vision encoder, the built-in
  speculative drafter (MTP-7) and the 188.8 GiB Engram tables are kept lossless.
- **Its quality is close to the native model.** From the publisher's own matched-engine tests:
  - SWE-bench Verified (100 tasks, 250 turns): 74 of 100 solved against 76 for the native 1214 model.
    The paired test finds no significant difference (p = 0.73).
  - On 15 unseen documents it agrees with the native model on the top token 93.54% of the time, the
    best in the publisher's matched comparison, ahead of a 3.00 bpw EXL3 build that is 22 GiB larger.
  - On a live Flare server (the publisher's 2x RTX PRO 6000 test) its distance from the native model
    (KL divergence 0.032) is about half that of eidonix PRQ 2.45 bpw (0.063). eidonix's DGX Spark
    package is a different 2.77 bpw build, not in that table.
  - On the DGX Spark build: 24 of 24 long-context needle tests (16K to 128K) passed.
- **It is made for this hardware and this engine.** The `gb10` branch ships a signed TP=2 deployment
  for the GB10 chip (SM121) and two nodes over RoCE. It runs on the unmodified Flare release binary:
  nothing to compile and no Python in the serving path. Flare checks the package against the
  publisher's signing key when it loads it (`--verify-weights`).

### What we measured on our pair

Two DGX Sparks (GB10, 128 GB unified memory each), dual-rail RoCE, Flare v0.7.11, `--memory-limit
-10G`, eight request slots, Engram on NVMe with a 1 GiB cache. Speed matrix on 2026-12-26, medians of
three repetitions, 200-token answers to short prompts; receipts in the working folder.

| Measure | Result |
|---|---|
| KV cache | 2,490,368 tokens (1,048,576 per request) |
| Prompt reading (prefill, 1 request) | 5.4K tok/s at 8K, 6.6K at 32K, 6.9K at 128K tokens |
| Writing, 1 request (decode speed of that request) | 55 tok/s code, 52 tok/s prose |
| Writing, 4 requests (all tokens over wall time) | 119 tok/s code, 111 tok/s prose |
| Writing, 8 requests (all tokens over wall time) | 148 tok/s code, 146 tok/s prose |
| Speculative decoding | 2.6 to 3.0 tokens per step (mean acceptance length) |
| Lowest available memory under load (MemAvailable) | 8.7 GiB (head), 9.2 GiB (worker) |
| Swapping | no request swapped out by Flare; host swap-out stayed at its baseline |
| Time from launching the ranks to a ready API | about 2 minutes, with the core already prepared |
| Recovery after rebooting both nodes (production armed, no login) | serving again 7 min 37 s after the head came back |

The table above comes from our own speed matrix: short chat prompts with answers capped at 200
tokens, and prefill prompts made of random token IDs. The publisher's figures (73.7 tok/s code, 158
tok/s at eight requests, 7.45K tok/s prefill) come from SparkModelBench, which allows answers of up
to 8,192 tokens and builds its prefill prompts by repeating one passage of text. The two sets of
numbers measure different workloads and cannot be compared directly.

We then ran SparkModelBench on the production server (commit `bda37d3`, with RigMark `946394fa`,
the RigMark revision the publisher used). The publisher ran an older protocol (2) and we ran the
current one (5), which draws fresh writing prompts each run. The publisher's server also had 16
request slots and a Flare build from GitHub main; ours has 8 slots and the v0.7.11 release.
So the workloads are close, not identical:

| SparkModelBench | This recipe (protocol 5, 2026-12-26) | Publisher (protocol 2, 2026-12-20) |
|---|---|---|
| Writing, 1 request: code / prose / structured | 71.9 / 48.8 / 107.5 tok/s | 73.7 / 44.5 / 100.3 tok/s |
| Output checks passed | 15 of 15 | 15 of 15 |
| 8 requests at once (all tokens over wall time) | 155.6 tok/s, 0.70 s to first token | 158.0 tok/s, 0.72 s |
| Prefill, cold, 8K / 32K / 128K / 256K | 6.48K / 7.31K / 7.53K / 7.49K tok/s | 6.36K / 7.15K / 7.46K / 7.45K tok/s |
| Prompt NLL (lower is better) | 0.8704 | 0.8708 |

Code writing and eight-request throughput are within 3% of the publisher's figures, and cold
prefill is within 3% at every length. Prose and structured writing were faster in our run. This
model package fixes the sampling temperature at 1.0, and the prompts and answer lengths differ, so
single runs vary. We see no sign of a speed regression. Our own matrix reads lower on prefill (6.9K
at 128K), perhaps because random token IDs, unlike repeated text, miss the Engram row cache. We
have not tested that.

**Why `-10G` here and `-12G` on the model card.** Flare sizes the KV cache from Linux
`MemAvailable`. From that it subtracts the `--memory-limit` reserve and about 1.1 GiB of buffers
it allocates later, mostly the 1 GiB Engram cache. This kit expects `vm.min_free_kbytes` = 1 GiB
on both nodes, because a GB10 can hard-reset when memory runs out; the preflight and the automatic
start refuse other values. That kernel reserve contributes to the gap between free and available
memory: when Flare planned its cache, our nodes had 14.6 GiB free but only 13.2 GiB available. With the card's `-12G`
on top of it, only 0.12 GiB was left for KV (109K tokens, too few for a 128K prompt). With `-10G`
the cache holds 2.49M tokens; the card reports 2.32M at `-12G`. The publisher's kernel settings are
not published, so we can't say exactly how much headroom matches. If you keep the stock
`vm.min_free_kbytes`, start from the card's `-12G`: set `MEMORY_LIMIT=-12G` and set
`MIN_FREE_KBYTES` in `window.conf` to the value both nodes report. Then check the KV pool and the
lowest available memory in the startup log and under load before you rely on it.

### What the kit adds around the engine

- A memory watchdog on each node that samples memory every second and stops the model when it runs
  low, to reduce the risk of a hard reset (running out of memory can hard-reset a GB10).
- A health supervisor that stops both halves cleanly when one of them fails.
- Start at boot and recovery after a failure, within a budget, through a watchdog timer (see
  `windows/lil-gb10/README.md`). To stop it for good: `window.sh disarm`, then `window.sh restore`.
- Pinned inputs: the package revision is pinned; the engine release, the publisher profile and the
  tokenizer are checked by hash, and the publisher key by fingerprint.
- One command to download, start, check identity, run a smoke test and keep serving.

## The TrellisMX v2 port (in progress)

Brandon M. Music's TrellisMX v2 package (2.445 bpw, trained with online QAD and on-policy
distillation) is smaller than the 2.65 bpw build above, so on two Sparks it would leave more memory
for the KV cache. It is published only for a single machine with two RTX PRO 6000 cards (SM120), and
its decoding kernels do not run on the GB10 chip (SM121). This port rebuilds it for two Sparks. It
then has to beat the production recipe above in a matched A/B test before it replaces it; that
recipe stays as the rollback.

| Step | What | State (2026-12-26) |
|---|---|---|
| 1 | Loader: the trained weights to safe files, every tensor mapped to the model, plus the speculative drafter and an export gate | **Done** (merged, Mac only, tested) |
| 2 | Decoding kernels ported to GB10 (`sm_121a`) | **Research done, porting not started** |
| 3 | Engine build and a small two-node test export | Not started |
| 4 | Full export, then quality and speed tests against the production recipe | Not started |
| 5 | Switch, only if it wins; the 2.65 bpw recipe is the rollback | Not started |

What step 2's research found:

- **The author's working kernels are CUDA C++ built for SM120.** Their CuTeDSL versions are
  incomplete, so the port either rewrites them in CuTeDSL on a FlashInfer fork or compiles the CUDA
  C++ for `sm_121a`. Tile sizes, stages and shared memory have to come from probes on GB10, not
  from the RTX PRO 6000 kernels.
- **The GB10 memory is slower** (LPDDR5x, about 273 GB/s), so the decode kernels need their own
  tuning; a bandwidth estimate puts the target at about 48–63 tok/s for one request.
- **DeepSeek's own DeepInfer engine does not help directly:** its MoE and mHC kernels need SM100
  features GB10 lacks, and it does not know the TrellisMX codec. Its model code is still useful as
  a numeric reference for correctness tests.
- **The Engram tables are shared.** The 1214 Engram files in the 2.65 bpw package are byte-identical
  to the TrellisMX v2 package's, so the port reuses the ones already on the nodes.
- **The production recipe doubles as the port's baseline.** Its speed and memory receipts are the
  numbers the port has to beat.

The export gate refuses every export until the step 2 kernels exist. Design and findings:
`docs/wave-1-loader-drafter.md`.

## Layout

| Path | What |
|---|---|
| `windows/lil-gb10/` | The production recipe: controller, settings, memory watchdog, smoke test, speed matrix. Its README is the runbook. |
| `overlay/hyperflare_recipes/recipes/deepseek41/npk2/` | NPK2 contract, schema adapter, provenance map, loader, export gate, drafter. Installed into a recipes checkout. |
| `patches/recipes/` | Small patches to the pinned recipes commit. |
| `tools/` | Header fetcher, safe `.pt` converter, input lock builder, overlay installer. |
| `recipes/inputs.lock.json` | Pinned inputs: HF commits, file hashes and sizes, upstream commits. Generated. |
| `tests/` | Unit tests (synthetic tensors plus real headers). |
| `docs/` | Wave notes and research. |

## Running the tests

```bash
uv sync
DSV41_INPUTS=/path/to/inputs-isolated uv run pytest -q
```

`DSV41_INPUTS` points to the isolated input folder: model metadata, fetched headers, the vetted
conversion index and the small adapter files (about 15 MB). The large rank files and base weights
are never needed on the Mac. Tests that need the folder skip when it is absent; the synthetic tests
always run.

## Installing the overlay into a recipes checkout

```bash
uv run python tools/install_overlay.py /path/to/hyperflare-recipes --dry-run
uv run python tools/install_overlay.py /path/to/hyperflare-recipes
```

The installer refuses a checkout that is not at the pinned commit, is not clean, or already has the
package.

## Credits

This kit stands on other people's work. Thank you to:

- **DeepSeek AI** for [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
  (MIT).
- **NVIDIA** for the [Hyperflare (Flare)](https://github.com/NVIDIA/hyperflare-inference) inference
  engine and recipes (Apache-2.0), the DGX Spark, and the quantization-aware distillation (QAD)
  method described in the [Model Optimizer guide](https://nvidia.github.io/Model-Optimizer/guides/quantization_aware_training_and_distillation.html).
- **Local Inference Lab** for the
  [2.65 bpw TrellisMX package](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE)
  this recipe serves (MIT): its quantization, its 268M-token QAD, the signed GB10 deployment, and the
  published quality and speed tests. Also for `hyperflare-recipes` and their FlashInfer and b12x
  kernel work.
- **Brandon M. Music** for [TrellisMX v2](https://github.com/brandonmmusic-max/TrellisMX-v2) and the
  [2.445 bpw TrellisMX v2 package](https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-Flare)
  (MIT), trained with online QAD and on-policy distillation, which the port in this repository builds
  for GB10. **Lambda Inc.** donated the compute for that training.
- **Luke Alonso** (b12x kernels) and **Martin Vit** (Flare multi-GPU and collective work).
- **Joshua Cartu** for the WARMIND DGX Spark guide, whose zero-swap memory reserve this recipe uses.
- **eidonix (D-Rock)** for the PRQ GB10 Flare package and its published DGX Spark measurements,
  which served as a reference point.
- **Enntity** for SparkModelBench and **Alex Ellis (OpenFaaS Ltd)** for RigMark, the benchmark
  used to compare this recipe with the publisher's run.

Licences and the per-component list are in `CREDITS.md` and `NOTICE`. This kit's own licence:
Apache-2.0.
