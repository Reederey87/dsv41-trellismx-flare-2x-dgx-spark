# Prior art for the loader and the drafter (W1-2)

Date: 2026-12-26. Read-only survey. Nothing was changed outside this file.

Path roots used below:

- `VL` = `dgx-spark/vllm/vllm`
- `HR` = `dgx-spark/hyperflare-recipes/hyperflare_recipes`
- `HI` = `dgx-spark/hyperflare-inference`
- `TM` = `dgx-spark/TrellisMX-v2`
- `HF` = `dgx-spark/DeepSeek-V4.1-Flash-1214-TrellisMX-Flare-2x-DGX-Sparks/inputs-isolated/hf-main`

## 0. Five facts that change the plan

1. **DeepSeek-V4.1 has no classic MTP layer.** Its `mtp.0..2.*` tensors are the 3-layer
   **DSpark block drafter**: a noise token fills the block, all three layers run in one pass,
   and a Markov head adds a sequential bias. Flare (`HR/recipes/deepseek41/config.py:25-50`)
   and vLLM (`VL/models/deepseek_v41/nvidia/dspark.py:7, 654-689`) both treat it that way.
   "Native MTP layer + step index" in the TrellisMX-v2 docs has no direct match in the base
   model.
2. **The trained adapters were not trained against any MTP layer.** `run_draft_align.py`
   builds the draft module with no `mtp_core` (`TM/qad/run_draft_align.py:261-262`). The
   fallback core is `h + embed(token)` (`TM/qad/hsm_hsgd_draft_align.py:891-897`). The head is
   a bare linear layer with no final norm (`TM/qad/run_draft_align.py:67-75`).
3. **The shipped drafter is weak.** `HF/draft_localspark_v4_mtp7_hsm_hsgd/draft_align_complete.json`
   reports 500 steps, alpha_1 = 0.318, alpha_2 = 0.084, and mean tokens per step 1.345
   (MC check 1.338). The target floor of 3.45 is marked `meets_target_floor: false`.
4. **No GlobalKVTap weights were shipped.** The draft folder has no
   `stage1_heads.safetensors`. Training also passed no `tap_deltas`. So the "pre_mtp0 tap" is
   only a LoRA + norm bridge on the input hidden state, with `tap_delta = 0`.
5. **The existing TrellisMX loader will not see this checkpoint.** It looks for
   `trellismx_tp2/` or `trellismx_tp{W}/` (`HR/recipes/deepseek41/trellismx.py:150-155`).
   The new files sit under `trellismx_v2/tp2/`. The resolver then returns `None`, and the
   recipe falls back to the normal MXFP4 expert path without an error. The NPK2 tensor keys
   also differ from the P8 keys (section 2.5).

## 1. vLLM

The top-level `deepseek_v41/` and `deepseek_v4/` folders only dispatch by platform
(`VL/models/deepseek_v41/__init__.py:21-31`). The NVIDIA code is in `nvidia/`.

### 1.1 Target weight names

- Prefix remaps: `layers.` → `model.layers.`, `embed.` → `model.embed.`, `norm.` →
  `model.norm.`, `mtp.` → `model.mtp.` (`VL/models/deepseek_v41/nvidia/model.py:1799-1805`).
- Suffix remaps: `head.weight` → `lm_head.weight`, `embed.weight` → `embed_tokens.weight`,
  `.ffn.gate.bias` → `.ffn.gate.e_score_correction_bias` (`model.py:1807-1811`).
- The target skips `mtp.`, `vision.`, `aligner.` and `image_` names (`model.py:1812-1820`).
- Scale names are renamed by regex. The suffix depends on the quant method (`model.py:1761-1798`).
- Stacked parameters: `w1`/`w3` → `gate_up_proj`; `attn.wq_a` + `attn.wkv` →
  `fused_wqa_wkv`; `compressor.wkv` + `compressor.wgate` → `fused_wkv_wgate`
  (`model.py:1594-1602`).
- Experts use `fused_moe_make_expert_params_mapping` (`model.py:1730-1743`). E8M0 scales are
  viewed as `uint8` and never converted (`model.py:1652-1660`).
- mHC tensors per layer, in FP32: `hc_attn_fn`, `hc_attn_base`, `hc_attn_scale`, plus the
  `hc_ffn_*` set (`model.py:527-570`). V4.1 has no learned `hc_head`. It collapses the
  four lanes with the last layer's FFN pre-mix (`model.py:1380-1386`).
- Engram lives only on `config.engram_layer_ids`, under `layers.N.engram`. It has
  `embed_tokens` (FP8 or MXFP4), `wkv`, `q_weight` and `k_weight`
  (`VL/models/deepseek_v41/common/engram.py:208-265, 1770-1804`).
- Engram heads are split across TP ranks by vocab start (`engram.py:508-535, 1072-1142`).
  The Engram pool turns the parameters into views of one pool shard. It needs TP=1 and copies
  in chunks of at most 64 MB (`VL/models/deepseek_v41/nvidia/ops/engram_pool.py:119-167`).
- Indexer tensors are `attn.indexer.wq_b`, `weights_proj`, `wk` and `k_norm`
  (`VL/models/deepseek_v41/attention.py:577, 1497-1544`).
- Compress ratios come from `config.compress_ratios[layer_id]`. MTP layers are included, and
  the allowed values are 0, 1 and 2 (`attention.py:410-458`).

### 1.2 Draft model

- V4.1 registers only a DSpark draft (`VL/model_executor/models/registry.py:747-750`).
- `_remap_dspark_name` (`dspark.py:654-689`):
  - `mtp.{s}.markov_head.embed.` → `markov_w1`
  - `mtp.{s}.markov_head.head.` → `markov_w2`
  - `main_proj`, `main_norm`, `norm` and `confidence_head` go to the model level
  - everything else goes to `model.layers.{s}.*`
- `context_wkv_proj` is built by copying each `mtp.i.attn.wkv` (`common/spec_decode.py:49-63`).
- Compute: `main_x = main_norm(main_proj(concat(target aux hiddens)))`. Then context KV is
  written into each layer's sliding-window cache. All three layers run in one block pass,
  then `hc_collapse`, `norm` and `lm_head` (`dspark.py:190-286, 460-462`).
- There is no per-step layer index. The Markov head is the only part that changes per step
  (`VL/v1/worker/gpu/spec_decode/dspark/speculator.py:246-259, 343-366`).
- The draft reuses the target's embedding and lm_head. It loads neither
  (`dspark.py:315-321`; `VL/v1/worker/gpu/spec_decode/dspark/utils.py:147-166`).
- For reference, the V4 (not V4.1) MTP chooses its layer by `spec_step_idx % num_mtp_layers`
  (`VL/models/deepseek_v4/nvidia/mtp.py:260, 274`). It can also reuse indexer top-k across
  draft steps (`VL/v1/worker/gpu/spec_decode/mtp/speculator.py:38-72`).

### 1.3 Parsers

- Both are thin adapters over `DeepSeekV41Parser`
  (`VL/tool_parsers/deepseekv41_engine_tool_parser.py:4-8`,
  `VL/reasoning/deepseek_v41_engine_reasoning_parser.py:4`).
- The DSML markers have a space after `｜DSML｜`: `<｜DSML｜ calls>`, `<｜DSML｜ invoke name="…">`,
  and `<｜DSML｜ parameter name=".." string="true|false">` (`VL/parser/deepseek_v41.py:17-27`).
- Reasoning uses `<think>` / `</think>` (`VL/parser/deepseek_v4.py:44-45`).
- A single streaming state machine handles both. A parameter value is decoded as JSON unless
  `string="true"` (`deepseek_v4.py:61-137, 226-267`).

### 1.4 What is worth taking

- A table of prefix, suffix and regex renames for the loader, and the same idea for the draft.
- Keep E8M0 bytes as `uint8`.
- Have the draft alias the target's embedding and head instead of loading them.
- Drop the checkpoint page cache before large host allocations (`model.py:970-982`). Flare
  already does this for TrellisMX (`trellismx.py:551-596`).

## 2. hyperflare-recipes (Flare v0.7.11 recipes)

### 2.1 (i) Registered speculative methods

- `RECIPE.speculative_methods` registers two methods (`HR/recipes/deepseek41/recipe.py:1110-1116`):
  - `"dspark"`: costs from `_rank_costs_table(3_043_840)`; no extra draft bytes, because it
    uses the checkpoint's own `mtp.*`
  - `"dfly2"`: an external DFly2-B6 checkpoint of 8,847,248,264 bytes, with `mixed_prefill=False`
- Default speculation (`recipe.py:1154-1161`): `draft_tokens=7`, `max_draft_tokens=7`,
  `token_capacity=128`, `packed_verification=True`, `draft_prefix_selection="gpu"`,
  `graph_budget=64`.
- The 1214 checkpoint is registered with `draft_bytes=7_932_874_632` (`recipe.py:1136-1145`).
- `SpeculationParameters` is in `HI/ignition/parameters.py:1020-1105`:
  - the `method` flag is `--speculative-method`, with choices taken from the recipe (`:1069-1075`)
  - `mtp_only` means "capture only MTP-enabled graphs" and defaults to `draft_tokens >= 1`
    (`:1076-1091`)
  - method names must be lowercase identifiers (`:1094-1095`)
- `SpeculativeMethod(ranks, draft_bytes, label, mixed_prefill)` is defined at
  `HI/ignition/declaration.py:227-233`.
- Bootstrap only accepts `None`, `"dspark"` or `"dfly2"` (`HR/recipes/deepseek41/bootstrap.py:573-574`).
  The non-DFly2 path allows up to 7 drafts, meaning width 8 (`bootstrap.py:593-598`).
  `--mtp-only` needs DSpark with depth above zero (`bootstrap.py:575-577`).

### 2.2 (ii) Draft weight containers

- `DSparkWeights` (`HR/recipes/deepseek41/weights.py:145-186`) has these fields:
  - `layers` (3 × `LayerWeights`)
  - `main_projection`, which loads `mtp.0.main_proj` sharded by rows (`weights.py:104-117`)
  - `context_kv`, a group of `mtp.{i}.attn.wkv`
  - `main_norm` (`mtp.0.main_norm.weight`)
  - `norm` (`mtp.2.norm.weight`)
  - `markov_embedding` (`mtp.2.markov_head.embed.weight`)
  - `markov_head` (`mtp.2.markov_head.head.weight`)
  - `confidence_head` (`mtp.2.confidence_head.proj.weight`)
  - `draft_head` (optional NVFP4 or MXFP8 copy of the target head)
- `LayerWeights(attention, experts, residual, engram)` is at `weights.py:95-101`.
  `ExpertWeights(router, correction, experts, shared, vision_correction, expert_trellis)` is at
  `weights.py:84-92`.
- `DFly2Weights(layers, mtp_fusion, norm, correction, draft_head, confidence_head)` is at
  `HR/recipes/deepseek41/dfly2_weights.py:114-123`. It reads a separate checkpoint with
  `model.layers.{i}.*`, `model.mtp_fusion.{enorm,hnorm,gate}` and `model.final_norm.weight`
  (`dfly2_weights.py:170-239`).
- `GlobalKVTapWeights` is a shared component, but **no DeepSeek-V4.1 code uses it**
  (`HR/components/global_kv_tap_weights.py:124-147`):
  - it holds 7 tensors: `in_norm`, `q_down`, `q_norm`, `q_up`, `attn_sink`, `o_down`, `o_up`
  - allowed placements are only `post_mtp2`, `pre_mtp2_ffn` and `pre_mtp1_ffn` (`:18`);
    **`pre_mtp0` is rejected** (`:47-59`)
  - default prefixes are `mtp.2.global_kv_tap`, `mtp.1.global_kv_tap`,
    `model.layers.mtp.{1,2}.global_kv_tap` and `global_kv_tap` (`:19-25`)
  - `PreparedGlobalKVTap` (`HR/components/global_kv_tap.py:980-1060`) already defaults to
    `cache_format="deepseek_v41"`, with a 288-byte latent record per token
  - it offers `forward_with_dequantized_kv` (`:1263`), `forward_fused_draft_tail` (`:1683`)
    and `forward_pre_ffn_4lane` (`:1762`)
  - only tests import it; the one live consumer is Mistral 5
    (`HR/recipes/mistral5/mtp.py:1606-1624`)

### 2.3 (iii) How the native `mtp.*` layers load today

- The loader only selects `mtp.*` names when `dspark=True` (`weights.py:712-719`).
- `load_layer(i, draft=True)` uses the prefix `mtp.{i}` (`weights.py:754-755`). Each draft
  layer has:
  - attention: `attn.wq_a`, `attn.wkv`, `attn.wq_b`, `attn.wo_a`/`wo_b`, `q_norm`, `kv_norm`
    and `attn_sink` (`weights.py:770-776`)
  - no compressor, indexer or Engram (`weights.py:777-791, 868`)
  - experts `ffn.experts.0..127` (`dspark_n_routed_experts`), the router `ffn.gate.weight` and
    `gate.bias`, and shared experts `ffn.shared_experts.w1/w2/w3` (`weights.py:838-866`)
  - mHC tensors `hc_attn_*`, `hc_ffn_*`, `attn_norm` and `ffn_norm` (`weights.py:874-876`)
- Draft experts never use TrellisMX, because the trellis path requires `not draft`
  (`weights.py:678`). They load as normal MXFP4 from the base checkpoint.
- `DSparkConfig` requires 3 layers, `markov_rank` 256, 128 experts, top-k 3, and compress
  ratio 0 on the MTP layers (`config.py:35-50`).
- Run time (`HR/recipes/deepseek41/dspark.py:240-301`):
  1. embed the tokens and expand them to 4 mHC lanes (`:248`)
  2. run the three `PreparedLayer`s (`:270-274`)
  3. `collapse_rmsnorm(residual, pre_mix, draft.norm)` returns the unnormed `head_hidden` and
     the normed `hidden` (`:285-293`)
  4. `head(hidden)` (`:294`)
- Context (`main_proj`, `context_kv`) and the Markov head run in `HR/components/dspark.py`
  (`PreparedContext:739`, `PreparedMarkov:1323`).

### 2.4 (iv) Where a new drafter plugs in

Option A: **extend `dspark`.** This is the smallest change.

- Add an optional field such as `mtp_d` to `DSparkWeights`, loaded from a side file. It must
  also go into the `@weight_container` field tuple (`weights.py:145`).
- In `PreparedDraft.__call__`, apply the bank to `hidden` after `collapse_rmsnorm` and before
  `self.head` (`dspark.py:285-294`). The step index is the slot inside the block
  (`metadata.sample_indices` groups rows by block, `:276-284`).
- Add partition annotations (`weights.py:1437-1487`).

Option B: **add a new method**, for example `"localspark"`. It touches every place that knows
about `dfly2`:

- `recipe.py:1110` (method and cost table) and `recipe.py:770-779, 814-845` (cost and byte hooks)
- `bootstrap.py:573-598` (validation) and `bootstrap.py:839-848` (`is_dfly2`-style property)
- `bootstrap.py:378-391` (`_forward_factories` draft factory)
- `bootstrap.py:2904-2921` (`ModelWeights.load` flags)
- `bootstrap.py:3509-3516` (`DSparkForwards(decoder, scratch, context, draft, markov)`,
  `block_size`, `logit_offset`)
- `tp3_policy.py:850` (`mtp_only` and `dspark` flags)

Option A keeps the KV pool and graph catalog unchanged. Option B is needed only if the drafter
stops using DSpark's block pass.

### 2.5 (v) The existing TrellisMX P8 loader

`resolve_trellismx_source` (`HR/recipes/deepseek41/trellismx.py:131-194`):

- Looks for `trellismx_tp2/` (or `trellismx_tp{W}/`) under the snapshot. The file name is
  `layer-{LLL:03d}-rank-{R}.safetensors`. It needs all 40 layers (`DS41_NUM_LAYERS = 40`,
  `:51`).
- Reads `tp_size` (or `world_size`) from the first file's header.
- The manifest hash is either `manifest.json` or a hash of every file's hash (`:109-128`).

`load_trellismx_layer_payload` (`trellismx.py:599-679`):

- Checks the header fields `tp_size`, `rank` and `layer`.
- Reads every key with mmap, or skips `w13_trellis_*` / `w2_trellis_*` when `load_streams=False`.
- Requires `intermediate_scales_fp16` with shape `[E, 3·I_local]` or `[E, 3, I]` (`:333-345`).
- Fills in `slice_begin` and `slice_end` when they are missing.
- Resharding from TP2 also uses `num_experts`, `hidden_size`, `local_intermediate_size`,
  `rate_set` and `csf_encoding` (`:348-512`).
- Other expected tensors:
  - replicated: `gate_up_suh_fp16`, `down_svh_fp16`, `coupled_sign_draw_u8`,
    `expert_rate_u8`, `expert_slot_u16` (`:58-64`)
  - scales: either `w13_scale_ue8m0` / `w2_scale_ue8m0`, or the row-base CSF set
    `*_scale_csf_{base,bitplane,exceptions,exc_index}` (`:267-305`)
  - per-tensor hashes in the header as `sha256_<key>`, checked only when every key has one
    (`:788-799`)

`load_ds41_trellis_experts` (`trellismx.py:734-807`):

- Builds `P8NativeTPMoE` from `P8TensorSource(cpu_tensors, metadata)`, then
  `prepare_trellismx_experts`, then `attach_trellismx_p8_runtime`.
- Each step runs inside `layer_transient_scope()`.
- Afterwards it drops the file pages, because the GB10's unified memory counts the page cache
  against free memory.
- It is called from `DeepSeekWeightLoader.load_experts` (`weights.py:678-693`). When TrellisMX
  is active, the base `layers.*.ffn.experts.*` are excluded (`weights.py:718-719`).

What this means for NPK2:

- The NPK2 sidecar keys are different (`TM/flare_integration/fi_npk2_adapter.py:615-640, 1016-1120`):
  - `expert_rate_u8` (decoupled, 3 rates) and `expert_slot_u16`
  - `s0_fc1_fp16`, or `s0_gate_fp16` + `s0_up_fp16`
  - `s0_down_fp16 [E, H]`
  - header fields: `schema`, `law`, `variant`, `bit_mode`, `rate_set`, `lane_ring_stride`,
    `residual_rank`, `decoupled_assignment_sha256`, and more
- There is no `intermediate_scales_fp16`. The P8 path would fail if pointed at these files,
  so a new loader is needed.
- The QAD overrides sit in each layer's **rank-0** file
  (`TM/encoder/eval_kld_zerofloor.py:683-761`):
  - `qad.dense.<name>.weight_fp8` + `.scale_e8m0` for `attn.wq_b`, `attn.wkv`, `attn.wo_a`,
    `attn.wo_b` and `ffn.shared_experts.w1/w3/w2`. These are MXFP8 with `[1,32]` blocks,
    times `s0_dense` per row.
  - `qad.param.*` for norms, `attn_sink`, `wq_a`, `hc_*`, the router, the indexer and Engram
    (`wkv`, `q_weight`, `k_weight`).
  - `qad.param.final_norm.weight` is in the last layer's rank-0 file (`:764-780`).
  - Flare's dense loader expects `[32,32]` block FP8 (`config.py:243`), so `qad.dense.*`
    needs a re-pack or its own linear container.

### 2.6 Ignition module-root rule

- The allowed module roots are `("ignition", "b12x")` plus any bound source roots
  (`HI/ignition/preparation/source_identity.py:17, 36-63`).
- `hyperflare_recipes/cli.py:13-20` binds just one root, `("hyperflare_recipes", package_root)`,
  through `ignition.cli.main(..., source_roots=...)` (`HI/ignition/cli/__init__.py:627-633`).
- The worker-assignment unpickler rejects any class or function outside those roots with
  "blocked pickle module" (`HI/ignition/preparation/host_ranks.py:305-321`). A test confirms
  unbound recipe modules stay blocked (`HI/tests/preparation/test_host_ranks.py:1712-1714`).
- Prepared-object state capture (`HI/ignition/preparation/forward_metadata.py:40-46`) only
  follows objects from those roots. So does the AOT cache key (`source_identity.py:66-140`).
- **What follows:** the new loader, weight containers and drafter must live inside the
  `hyperflare_recipes` package, for example
  `overlay/hyperflare_recipes/recipes/deepseek41/...`. The kit already has `overlay/hyperflare_recipes/`.
- The other choice is a kit entry point that calls `ignition.cli.main` with a second
  `(label, path)` root. That is a larger change.

## 3. TrellisMX-v2

### 3.1 Tensor names and shapes (verified against the HF headers)

`HF/draft_localspark_v4_mtp7_hsm_hsgd/mtp_d_adapters.safetensors`: 6 tensors, all BF16,
7,025,744 bytes. This is the `MTPDAdapterBank.state_dict()` (`TM/qad/mtp_d_adapters.py:586-639`).

| Key | Shape | Role |
|---|---|---|
| `pre_mtp0_tap.norm.delta_weight` | `[7, 5120]` | step RMSNorm delta (bridge) |
| `pre_mtp0_tap.lora.lora_A` | `[7, 16, 5120]` | bridge down, r = 16 |
| `pre_mtp0_tap.lora.lora_B` | `[7, 5120, 16]` | bridge up |
| `mtp_hidden_norm.delta_weight` | `[7, 5120]` | step RMSNorm delta (hidden) |
| `mtp_hidden_lora.lora_A` | `[7, 32, 5120]` | hidden down, r = 32 (`a_proj`) |
| `mtp_hidden_lora.lora_B` | `[7, 5120, 32]` | hidden up (`b_proj`) |

- In total: 3,512,320 parameters, 6.70 MiB.
- Config from `mtp_d_manifest.json`: hidden alpha 64, tap alpha 32, `norm_eps = 1e-20`,
  `tap_placement = "pre_mtp0"`, `tap_stage_idx = 0`.
- The header also holds `student_artifact_sha256 = c16d6220…` and `codec_lock_sha256 = e98d8de3…`.
  The loader must check both (`mtp_d_adapters.py:154-194, 952-1008`).

`adapter_model.safetensors` holds 44 BF16 tensors in a per-step PEFT-style layout
(`mtp_d_adapters.py:826-871`). The values are the same as above:

- `base_model.model.mtp.step_{d}.hidden_proj.lora_A.weight [32, 5120]`, `…lora_B.weight [5120, 32]`,
  and `…hidden_norm.delta_weight [5120]`, for d = 1..7
- `base_model.model.mtp.0.global_kv_tap.step_{d}.bridge.lora_A.weight [16, 5120]`,
  `…bridge.lora_B.weight [5120, 16]`, and `…in_norm.delta_weight [5120]`
- `base_model.model.mtp.0.main_proj.lora_A/B.weight`, which is only a copy of step 1

`adapter_config.json` lists r = 32, alpha 64, and equal `step_merge_weights` of 1/7. **Load
`mtp_d_adapters.safetensors`.** The PEFT file holds the same values split by step.

`stage1_heads.safetensors` (the 7-key folded GlobalKVTap) would only be written if tap state
were passed in (`mtp_d_adapters.py:900-918`). It was not, so the file is missing.

### 3.2 Application formula (from the training code that produced the weights)

Steps d run from 1 to 7. The tensor index is `d - 1`. The norm and its `(1 + delta)` weight run in
FP32 and are cast back to the input dtype; both LoRA matmuls, the scale and the residual add run
in the input dtype (BF16 in serving). The kit's reference matches the training module bit for bit
(wave 1 test `test_adapter_math_matches_training_code`).

```
c      = h_in + tap_delta                                   # tap_delta = 0 (none trained)
n      = c * rsqrt(mean(c^2) + 1e-20) * (1 + tapnorm_delta[d-1])
h_pre  = c + 2.0 * (B_tap[d-1] @ (A_tap[d-1] @ n))           # 2.0 = 32 / 16
h_core = core(h_pre, e_tok)                                  # training: h_pre + embed(token)
n2     = h_core * rsqrt(mean(h_core^2) + 1e-20) * (1 + hnorm_delta[d-1])
h_d    = h_core + 2.0 * (B_h[d-1] @ (A_h[d-1] @ n2))         # 2.0 = 64 / 32
logits = h_d @ W_head^T                                      # no final norm
h_in(d+1) = h_d                                              # recurrent
```

Sources:

- Bridge: `mtp_d_adapters.py:474, 519-522`.
- Hidden adapter: `:659-669`.
- LoRA scaling, `alpha / r`: `:382-383, 439-450`.
- Norm with base weight `None`, so `1 + delta`: `:280-292, 330-349`.
- One draft step: `TM/qad/hsm_hsgd_draft_align.py:880-898`.
- Unroll and alignment of positions: `hsm_hsgd_draft_align.py:1068-1159`.

At step 1, `h_in` is the target's final hidden **after** `final_norm`, with the mHC lanes
collapsed (`TM/qad/run_draft_align.py:102-111`; `TM/qad/student_ds41_v2.py:5142-5143`).

Because the adapters sit at the end, just before the head, the closest Flare hook is the normed
`hidden` in DSpark, right before the head (`dspark.py:285-294`). Use the block slot as `d`.

### 3.3 The integration sketch is not the trained contract

`TM/flare_integration/hr_ds41_npk2_recipe.py:1431-1612` defines three pieces:

- `PreMTP0GlobalKVTap` (KV source layer 20, index source layer 36)
- `MTPDStepAdapters` with `a_proj [7, r, H]` and `b_proj [7, H, r]`
- `LocalSparkV4DraftModule`

All their weights are seeded random numbers. The order is tap, then `h + mtp0_proj·h`, then
`h + b(a h)`, then RMSNorm, then the head. The adapter step has **no scaling and no step
norm** (`:1544-1549`). Use it for shapes and byte budgets only. The formula in 3.2 must win.
`a_proj` and `b_proj` map to `lora_A` and `lora_B` (r = 32 for the hidden bank, r = 16 for
the bridge).

## 4. Adopt / do not adopt

Adopt:

1. Put all new loader and drafter code under the `hyperflare_recipes` package, through the
   kit's `overlay/hyperflare_recipes/`. Anything else is blocked by Ignition's unpickler.
2. Write a new NPK2 sidecar resolver for `trellismx_v2/tp2/`. It should mirror
   `resolve_trellismx_source`: check all 80 files, check `tp_size`/`rank`/`layer` in each
   header, and bind the manifest hash. It must **fail closed** if `trellismx_v2/` exists but
   does not validate. Never fall back to the MXFP4 experts without an error.
3. Reuse the P8 loader's memory pattern: build in a transient scope, persist into CoreStorage,
   free the CPU tensors, `gc.collect()`, then drop the page cache.
4. Apply `qad.dense.*`, `qad.param.*` and `qad.param.final_norm.weight` from the rank-0 files,
   using the name table in `eval_kld_zerofloor.py:683-706`. The trained weights use `[1,32]`
   MXFP8 scale blocks with their own row scales; converting them to the recipe's 32x32 blocks
   cannot keep independent row scales, so bind the 1x32 format as trained (W3-16).
5. For the drafter, extend `dspark` (option A), as an optional, default-off arm only. The wave 1
   decision serves stock `dspark` first (see `wave-1-loader-drafter.md`). Add an
   `MTPDAdapterBank` container and apply the hidden-adapter formula per block slot after
   `collapse_rmsnorm`, before the head. Keep `mtp_only` and depth 7. Flare sizes the DSpark block
   from the draft depth, so the default block has 7 slots, one per trained step.
6. Do not serve the `pre_mtp0` tap bridge: DSpark has no attachment point for it. The kit keeps
   its math only for parity tests (`tap_delta = 0`).
7. Check `student_artifact_sha256` and `codec_lock_sha256` from the adapter header against the
   loaded checkpoint.
8. Take vLLM's declarative rename table and its "draft aliases the target head" pattern.

Do not adopt:

1. Do not wire `PreparedGlobalKVTap` at `pre_mtp0` now. There are no trained tap weights, the
   allowlist rejects `pre_mtp0`, and it would cost graph time for no gain.
2. Do not use `hr_ds41_npk2_recipe.py`'s draft modules as the runtime. Their weights are random
   and the adapter math differs.
3. Do not point `load_ds41_trellis_experts` at NPK2 files. The keys and scale layout differ.
4. Do not load `adapter_model.safetensors` (same data, per-step split) and do not use
   `step_merge_weights` averaging. The adapter is per step by design.
5. Do not expect speed from this drafter as shipped. Measured mean tokens per step is 1.35
   against a 3.45 floor, and it was trained on a surrogate core with no MTP layer. Compare it
   with the stock DSpark (`--speculative-method dspark`, no adapters) before spending kernel
   work. It may need retraining against the real DSpark block.
6. Do not use vLLM's V4 `spec_step_idx % n_layers` MTP model for V4.1. V4.1 has no such layer.
