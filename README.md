# DeepSeek-V4.1-Flash-1214 on 2x DGX Spark (Flare)

A kit to serve DeepSeek-V4.1-Flash-1214 on two NVIDIA DGX Spark (GB10) machines with the stock NVIDIA
Hyperflare (Flare) v0.8.0 engine, one model split across both machines (tensor parallel 2 over RoCE). It
runs in production on our own pair. The recipe lives in `windows/lil-gb10/`, and its README is the runbook.

## What it serves

| | |
|---|---|
| Package | aliasocracy's [WARMIND-1214 v4.2 GB10 TP2 core](https://huggingface.co/aliasocracy/WARMIND-1214-BVT33-PAIR8K-DUO-v4.0-Flare-GB10-TP2), `gb10` branch, commit `1beb7a3d`, signed deployment `gb10-tp2-cluster` |
| Engine | official Flare v0.8.0 release binary, checked by hash; nothing to compile, no Python in the serving path |
| Requests at once | 16 |
| Context | 1,048,576 tokens per request |
| Input | text and images |
| Model name clients use | `deepseek-v4.1-lil-2.65`, kept from the previous package so clients need no change |
| Production since | 2026-12-31 |

The package combines eidonix's BVT v3.3 codec, Festr's PAIR8K mixture-of-experts bank at 2.60 bits per
weight, a full-weight quantization-aware distilled (QAD v2.2) spine and a seven-token speculative drafter
(MTP-7), all signed for the GB10 chip and two nodes. The publisher chose that drafter over a wider one after
profiling both on GB10: the wider one matched it for one request and cost 14.5% at 16 requests.

**Steering.** The package carries a per-request dial, `core_parameters.steering_scale`, from 0.0 to 1.0.
At 0.0 (the default when a request leaves it out) the publisher reports bit-exact output of the stock QAD
model; 1.0 is the steered WARMIND model, which lifts refusals. The kit sets no server-wide value, so only
a client that asks for steering gets it:

```json
{"model": "deepseek-v4.1-lil-2.65", "messages": [{"role": "user", "content": "Hi"}], "core_parameters": {"steering_scale": 1.0}}
```

**Thinking.** Thinking is on by default at `high`. On Flare v0.8.0 the chat endpoint takes
`reasoning_effort` `none` (thinking off), `low`, `high`, `xhigh` or `max`; we checked all five against the live server on 2026-12-31. It ignores
the `thinking: {type: ...}` object of DeepSeek's own API, so `reasoning_effort: "none"` is the way we turn
thinking off (Flare's API notes list other forms we have not tested). The reasoning arrives in
`reasoning_content`.

## Why this package

- **More room for conversations.** Loaded, it takes 100.5 GiB per node, against 102.3 GiB for the 2.65 bpw
  package we served before (Flare's own figure when it plans the cache, same engine). On our pair that
  buys 3.99 million tokens of KV cache instead of about 2.6 million, and room for 16 users instead of 8.
- **Faster under load.** At 8 users the per-request writing speed averages 12% higher than with the
  previous package, and 16 users together reach 265 tokens per second. Single-user speed is about the same
  on average across six tasks (+0.2%), though some tasks are slower and some faster.
- **Made for this hardware.** The `gb10` branch ships a signed TP2 deployment for GB10 (SM121) over direct
  RoCE. Flare checks the package against the publisher's key when it loads it (`--verify-weights`).
- **Quality.** The quantized spine is trained to reproduce the full model (QAD), and the publisher reports
  exact needle recall to 192K tokens, passing tool, math and vision checks, and zero drift at steering 0.0.
  These are the publisher's checks. We have run our own speed and tool-calling checks (below), not a
  quality benchmark.

## What we measured on our pair

Two DGX Sparks (GB10, 128 GB unified memory each), dual-rail RoCE, Flare v0.8.0, `--memory-limit -10G`,
16 slots, Engram tables on NVMe with a 1 GiB cache. Window `lil-20261231T010649Z` on 2026-12-31: six writing
tasks, answers of up to 512 tokens, temperature 1.0 and top_p 1.0 (the package's sampling defaults), three
repetitions (eight for one-request writing), every prompt fresh, no client traffic.

| Measure | Result |
|---|---|
| KV cache | 3,990,400 tokens (1,048,576 per request) |
| Prompt reading, one request, no cache | 5.5K tok/s at 8K, 6.1K at 16K, 6.5K at 32K, 6.6K at 64K, 6.8K at 128K |
| Very long prompts, one at a time, cold | 6.7K tok/s at 128K, 6.8K at 256K, 384K and 512K tokens, each read in full |
| Writing, 1 request | 61.5 tok/s |
| Writing, several requests (tokens per second of each batch, averaged) | 88 tok/s at 2 requests, 129 at 4, 180 at 8, 265 at 16 |
| Speculative decoding (mean acceptance length) | 3.0 to 3.2 tokens per step |
| Tool calling (DeepSeek's DSML format) | 20 of 20 on round trip, named, required, JSON schema and parallel calls |
| Lowest available memory under load | 9.0 GiB (head), 9.3 GiB (worker); swap-out 0 and 1 page over the whole run |
| Start to ready API | about 2.5 minutes with the package already downloaded |

The publisher reports 270.5 tok/s at 16 requests, 176.4 at 8, and 7.1K to 7.2K tok/s cold prefill, on a
Flare build from GitHub main with seven fixes that came after v0.8.0. For one request it reports 49.2 tok/s
on prose and 80.4 tok/s as the mean of five workloads, two of which (JSON and counting) draft unusually well
at 100 to 128 tok/s; ours averages six mixed tasks. Different engine builds and workloads make the two sets
not directly comparable.

**Against the previous package** (2.65 bpw, same engine, same bench; one WARMIND run against two runs of the
old package, compared cell by cell rather than through the pre-registered speed gate): writing speed for
one or two requests is about the same on average, at 4 and 8 requests the per-request speed averages 6% and
12% higher, and short prompts read faster (+7% at 8K for one request, and up to about 2.1 times as fast when
several requests read at once). The longest single prompts read 1 to 2% slower, about one run's noise.

### Why our cache is smaller than the model card's

The card reports 12.85 million KV tokens, with `--memory-limit` left out (Flare's built-in margins only).
Flare sizes the KV cache from the memory Linux reports as available after the model loads, minus the
`--memory-limit` reserve and about 1.2 GiB of buffers it allocates later (mostly the 1 GiB Engram cache).
We keep a 10 GiB reserve and `vm.min_free_kbytes` at 1 GiB on both nodes, because a GB10 can hard-reset
when memory runs out. With that reserve the lowest available memory under load is about 9 GiB. We expect a
smaller reserve to buy more cache and take roughly the same amount out of that margin, so we keep it until
a window measures the trade.
If you run the stock `vm.min_free_kbytes`, set `MIN_FREE_KBYTES` in `window.conf` to the value both nodes
report, and check the KV pool and the lowest available memory before you rely on it.

## What the kit adds around the engine

- **One command** to download, start, check identity, run a smoke test, keep serving and bench.
- **Pinned inputs.** The package revision is pinned. The engine release, publisher profile and tokenizer are
  checked by hash, and the publisher key by fingerprint. Each publisher has its own profile file, so the
  previous package's kits keep working beside this one.
- **A memory watchdog** on each node. It samples memory twice a second and stops the model when memory runs
  low. It is a backstop that lowers the risk of a hard reset: a process stuck in a GB10 memory allocation may
  not die even when killed, so the real guard is never starting a load that does not fit.
- **Start at boot and recovery after a failure**, within a budget, through a watchdog timer.
- **A recovery transaction around every experiment.** A deadline that survives a reboot brings the
  known-good setup back, and so does a failed candidate.
- **A client gate.** Clients reach the model only through a loopback forward that opens for the known-good
  setup alone, so a candidate under test never serves real requests and benchmarks stay clean.
- **A health supervisor** that stops both halves cleanly when one of them fails.
- **A speed gate** that compares two setups in alternating restarts against margins and noise written down
  before the first restart. A **long-prompt ladder** reads fresh prompts of 128K to 512K tokens. An optional
  **tool-calling smoke** (`window.sh smoke --dsml-trials 20`) runs each check 20 times.
- **A planned night stop** that keeps the boot-time start enabled.

## Running it

The runbook in `windows/lil-gb10/README.md` covers staging, a first install, experiments and adoption.
Upgrading a cluster that already serves looks like this, on the head node as the cluster user, with `K`
the runtime tree (`/home/nvidia/dsv41-flare`):

```bash
$K/kit/<old>/window.sh experiment begin          # close the client gate, register the way back
$K/kit/<new>/window.sh install                   # binary, publisher profile and config on both nodes
$K/kit/<new>/window.sh preflight
systemd-run --user --collect --setenv=DSV41_ONLINE=1 --unit dsv41-lil-serve \
    /bin/bash $K/kit/<new>/window.sh serve       # survives a dropped ssh session; ONLINE only for a new revision
```

`systemd-run` returns as soon as the unit starts; follow it with `journalctl --user -fu dsv41-lil-serve`
and wait for the unit to finish. `serve` fails if a required start-up check fails, or if the bench fails or
skips a row, and it can leave the candidate serving so you can look at it; `kept` alone is not a pass. Read
the complete receipts and compare them with the known-good setup: the pre-registered speed gate needs
alternating restarts of both setups (see the runbook); a one-run comparison, as for WARMIND, is an owner
decision. Only with the owner's go make it production with `$K/kit/<new>/window.sh experiment adopt`.
Otherwise `window.sh experiment end` brings the known-good setup back.

`window.sh disarm` followed by `window.sh restore` stops production on purpose, and `window.sh arm` turns it
back on.

**Going back to the previous package.** The 2.65 bpw package (Local Inference Lab, commit `72eace01`, 8 slots)
stays in the model cache. Kits `c2c1ffa13f5c` (Flare v0.7.11) and `4f20e9f9162b` (Flare v0.8.0) serve it.
Open an experiment, serve one of them and adopt it. A bare `restore` only stops the current server until
the watchdog's next check starts the adopted kit again.

## Layout

| Path | What |
|---|---|
| `windows/lil-gb10/` | The recipe: controller (`window.sh`), settings (`window.conf`), memory watchdog, smoke test, speed matrix (`bench.py`), long-prompt ladder, staging. Its README is the runbook. The folder keeps its first name because unit names and window labels on the cluster use it. |
| `tools/` | Offline helpers: `speed_gate.py` (the pre-registered A/B verdict) and `graph_report.py` (graph selection per speculative depth). |
| `tests/` | Unit and golden tests for the controller and its helpers. |

## Running the tests

```bash
uv run pytest -q
uv run ruff check .
```

## History

- **2026-12-26:** first production package, Local Inference Lab's 2.65 bpw TrellisMX core with 268M tokens of
  QAD, on Flare v0.7.11 with 8 slots. A `-10G` reserve replaced the card's `-12G`, which left too little
  memory for a 128K prompt on our nodes.
- **2026-12-27 to 12-30:** safety work (memory watchdog, recovery transaction, client gate, speed gate).
- **2026-12-30:** the stock Flare v0.8.0 release. The owner chose it partway through an alternating test,
  as an owner decision outside the pre-registered rule. Tool calling improved. The final speed verdict was
  inconclusive: prompt reading measured -1.0%, and its bounds did not rule out a loss past the 2% margin.
- **2026-12-31:** the WARMIND-1214 v4.2 core with 16 slots, the first production kit on v0.8.0.

## Credits

This kit stands on other people's work. Thank you to:

- **aliasocracy** for the [WARMIND-1214 GB10 TP2 package](https://huggingface.co/aliasocracy/WARMIND-1214-BVT33-PAIR8K-DUO-v4.0-Flare-GB10-TP2)
  this recipe serves (MIT), and to the people behind it: **D-Rock (eidonix)** for the BVT v3.3 codec,
  **Festr (voipmonitor)** for the PAIR8K bank, its runtime and the QAD v2.2 retraining, **Brandon M. Music**
  for the QAD and BVT/PAIR8K collaboration, and **Joshua Cartu (jcartu)** for the WARMIND-1214 core, its
  steering sidecar and the WARMIND DGX Spark guide whose memory reserve this recipe uses.
- **DeepSeek AI** for [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT).
- **NVIDIA** for the [Hyperflare (Flare)](https://github.com/NVIDIA/hyperflare-inference) engine and recipes
  (Apache-2.0), the DGX Spark, and the QAD method described in the
  [Model Optimizer guide](https://nvidia.github.io/Model-Optimizer/guides/quantization_aware_training_and_distillation.html).
- **Local Inference Lab** for the
  [2.65 bpw TrellisMX package](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE)
  this recipe served first and keeps as its rollback (MIT), and for `hyperflare-recipes` and their
  FlashInfer and b12x kernel work.
- **Brandon M. Music** for [TrellisMX](https://github.com/brandonmmusic-max/trellismx-sub3bit-engram-kit), the
  per-expert format the previous package builds on.
- **Luke Alonso** (b12x kernels, Flare runtime) and **Martin Vit** (Flare multi-GPU and collective work).
- **Enntity** for SparkModelBench and **Alex Ellis (OpenFaaS Ltd)** for RigMark, used to check our first
  package against its publisher's run.

Licences and the per-component list are in `CREDITS.md` and `NOTICE`. This kit's own licence: Apache-2.0.
