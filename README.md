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

For comparison, the publisher reports 7.45K tok/s prefill, 73.7 tok/s code at one request and 158
tok/s at eight, with the model card's `-12G` reserve and its own prompts and answer lengths. We use `-10G`: with `-12G` our nodes had room
for only 109K KV tokens, too few for a 128K prompt.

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

The published TrellisMX v2 package of this model only runs on a single machine with two RTX PRO 6000 cards.
It cannot run on DGX Spark. The plan is to add the missing pieces so the model can be rebuilt for
two Sparks, in five steps:

1. A loader that turns the trained weights into safe files and maps every tensor to the model,
   plus the speculative drafter. **Done (Mac only, tested; no kernels yet).**
2. The decoding kernels, ported to the GB10 chip.
3. The engine build and a small test export across both machines.
4. The full export and the quality and speed tests.
5. The production switch, with the current model kept as the rollback.

Status: step 1 is done. The export gate refuses every export until the step 2 kernels exist. The
production recipe above runs on the Sparks meanwhile. Design and findings: `docs/wave-1-loader-drafter.md`.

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

Licences and the per-component list are in `CREDITS.md` and `NOTICE`. This kit's own licence:
Apache-2.0.
