# Wave 1: loader, drafter and the safe inputs (Mac only)

Date: 2026-12-26. Scope: TODO W1-1..W1-12. Nothing in this wave touched the Sparks, a GPU or the
running GLM deployment. The engine is NVIDIA Hyperflare (Flare) v0.7.11; vLLM was read only as a
reference.

Related notes: [research-exa.md](research-exa.md) (issue sweep, pins, upstream watch) and
[prior-art-loader-drafter.md](prior-art-loader-drafter.md) (what Flare, recipes, vLLM and the
TrellisMX-v2 sources already do).

## What this wave delivers

| Piece | Where | What it does |
|---|---|---|
| Header fetcher | `tools/hf_headers.py` | Reads only the safetensors header of a remote file with bounded HTTP range requests. Follows at most five HTTPS redirects itself and never reads a redirect body. Fails closed. |
| Safe converter | `tools/pt_convert.py` | Turns `student_trainable.pt` into hashed safetensors after auditing the archive and the pickle. |
| Input lock | `tools/build_lock.py`, `recipes/inputs.lock.json` | Pins every input: HF commits, file sizes and hashes, upstream repo commits, and the evidence files. |
| Overlay installer | `tools/install_overlay.py`, `patches/recipes/` | Copies the NPK2 package into a recipes checkout at the pinned commit and applies the guard patch. It claims the package folder with an exclusive create first. On failure it removes that folder, reverse-applies only its own patches, and reports anything it could not undo. |
| Contract | `overlay/.../npk2/contract.py` | Codec constants, layer tables, lock and manifest checks, canonical digests. |
| Schema adapter | `overlay/.../npk2/schema.py` | Validates every rank file and builds the decoder streams. |
| Provenance map | `overlay/.../npk2/provenance.py` | Says where every served tensor comes from, against exact inventories. |
| Loader + export gate | `overlay/.../npk2/loader.py` | Finds and verifies an NPK2 snapshot; refuses an export that cannot run on 2x GB10. |
| Drafter | `overlay/.../npk2/drafter.py` | Loads and checks the MTP-D adapter bank; plans the drafter (stock `dspark` by default). |
| Tests | `tests/` | 111 tests. 69 run anywhere with nothing else present (synthetic tensors, the vendored 4.7 KB author lock). 6 installer tests need the hyperflare-recipes clone. 36 need the real headers and metadata (`DSV41_INPUTS`); one of them also needs the TrellisMX-v2 clone. Each group skips without its input. |

## Trust boundary (W1-7)

`student_trainable.pt` is a pickle. Loading a pickle can run code, and `weights_only=True` alone
has been bypassed twice (CVE-2025-32434 below torch 2.6, CVE-2026-24747 below torch 2.10). The
converter stacks these checks before it calls `torch.load`:

1. The source must match the pinned SHA-256 (required on the command line), and torch must be 2.10
   or newer. The command line also refuses to run without `python -I`.
2. The archive: a plain zip that starts at byte 0 (no prefixed or concatenated archive), unique
   member names, one root folder, only the members a `torch.save` checkpoint writes, exactly one
   `data.pkl` of at most 64 MiB. The `data.pkl` bytes from torch's own archive reader must equal
   the ones Python's `zipfile` returns, so the stream that is audited is the stream that is loaded.
3. The pickle, disassembled with `pickletools` (which never runs it): every opcode must be on a
   plain-data allowlist (no `INST`, `OBJ`, `NEWOBJ`, `BUILD`, `EXT*` or text `PERSID`), the stream
   must end at its single `STOP`, and every imported global must be on `ALLOWED_GLOBALS`:
   `OrderedDict`, the tensor and parameter rebuild helpers, the typed storages and the dtypes. The
   real file uses five of them.
4. Then `torch.load(weights_only=True, mmap=True)`, a bit-exact read-back of every shard, and a
   second hash of the source at the end, so a file changed during the run is caught.
5. Output goes to a staging folder next to the destination and is published with one rename only
   after every check passes. The destination must not exist yet, so a failed run never publishes.
   The staging folder is then deleted; if that deletion fails, the error names the folder to remove.

It runs with `env -i`, `python -I`, from an empty working folder, away from keys and runtime trees.
That is process hygiene, not an OS sandbox: the process keeps the user's file and network access,
which is why the audit comes before the load.

Receipt for the real file (source sha256 `0192173d…`):

- Globals found: `OrderedDict`, `BFloat16Storage`, `CharStorage`, `FloatStorage`,
  `_rebuild_tensor_v2`. 836 archive members, one pickle stream of 96,505 bytes. No optimizer state.
- Contents (830 tensors): bf16 master weights, rank-0 `s0` slices for 48 of the 384 experts,
  router biases and `mxfp8_prev_exp`.
- Four shards. Two runs give byte-identical files: `941a330c…`, `007b52bd…`, `1edbc06d…`,
  `c02679e9…`. An earlier version wrote three metadata keys per shard; the safetensors writer keeps
  them in an unordered map, so the header (and the file hash) changed between runs while the tensor
  data did not. Metadata is now one sorted JSON value, and a test converts twice and compares.

The trainable file is a cross-check source only. Its inventory is checked exactly (below), and
every weight in it has an exported counterpart in the rank-0 files, which are what we serve.

## Inputs lock (W1-5)

`recipes/inputs.lock.json` is generated, never hand-edited. It holds:

- HF `main` `a80196e8` with every file's size and SHA-256. Small files are read from the local
  copy only after their git blob id matches HF's for that revision. The 80 rank files are checked
  three ways (HF, the manifest, `SHA256SUMS.txt`). `gb202` `84c65870` is recorded as reference
  only: the RTX PRO 6000 package, not an input.
- Base `deepseek-ai/DeepSeek-V4.1-Flash-1214@8108c1f4` (48 shards, 475.26 GiB). HF `main` of the
  base has moved to `1589ebaa`, a README-only change.
- Evidence files pinned by SHA-256: both fetched header files and the conversion index. Each
  header file must name the pinned revision and cover exactly the HF tree's safetensors files (82
  for the checkpoint, 48 for the base), each with the tree's size and LFS id. The conversion index
  must come from the pinned `student_trainable.pt`, its tensor list must equal its weight-map keys,
  and each shard's tensor count, size and SHA-256 must match the file on disk.
- Canonical digests: lock `e98d8de3…` (raw `4782dc79…`), student manifest `c16d6220…` (raw
  `e5e913cb…`).
- Git pins; the builder fails if a local clone is missing or lacks the commit:

| Repo | Pin | Why |
|---|---|---|
| Flare | `bf94837e` (v0.7.11) | Owner's target. |
| hyperflare-recipes | `4f52e72b` | The last commit before #652. #652 moved the fused RoCE norm to proxy ABI 16, and v0.7.11 ships ABI 15. This pin already has #597, #659 and #706. |
| FlashInfer | `5c91d242` | Includes #742 (GB10 work). v0.7.11 tracks FlashInfer `main` by branch, so it must be pinned. #770 (`b22b8efe`) is a possible regression to test on silicon (W2-12). |
| TrellisMX-v2 | `92b831ce` | Codec and training source. |

Sizes: rank files 162.27 GiB (rank 0 84.85, rank 1 77.42), base 475.26 GiB.

## Schema adapter (W1-9)

The shipped rank files come from the QAD writer (`qad/run_wave1_qad.py`), not from the integration
sketch in the TrellisMX-v2 docs. Per rank file:

- Experts grouped by rate (`r20`..`r40`, 64..128 bytes per 256-weight tile, 23040 tiles per expert
  matrix per rank): `rNN.{gate,up,down}.{expert_ids, trellis, s0_fp16}`. Rates can differ per rank.
- `expert_rates_u8 [384,3]`, the Hadamard signs (`gate_up_suh_fp16`, `down_svh_fp16`, per-expert
  `down_in_signs_fp16`), the rank-64 sidecar split 32 per rank (`moe_sidecar.u_bf16`, `v_bf16`, v
  stored transposed) and `dense.*.s0_dense_fp16` for the seven dense roles.
- Rank 0 only: `qad.dense.*` (FP8 E4M3 weights with 1x32-block e8m0 scales; the base uses 32x32
  blocks) and `qad.param.*` (norms, `wq_a`, hyper-connection, router gate and bias). The indexer
  `wq_b`/`weights_proj` appear exactly on layers 2, 8, 14, 20, 24, 28, 32, 36; `wk`/`k_norm` on
  2, 8, 14, 20; the Engram tensors on 1 and 14; `final_norm` on 39. These match the base config's
  `index_source_layer_ids`, `kv_source_layer_ids` and `engram_layer_ids` (tested).

`RankFileSchema.from_header` checks the exact metadata keys and values, the gain table, the rate
groups (they must add up to 384 experts per matrix), the rank-0-only keys with their per-layer
rule, and rejects any unexpected tensor. `validate_rank_payload` checks values: expert ids stored
as int32 vectors of the group's size, sorted, disjoint and covering every expert; ids agreeing with the rate column; positive finite scales; ±1
signs; a finite sidecar; no FP8 NaN codes; no e8m0 `0xFF`. The override checks
(`validate_overrides`) also run when rank 1 loads rank 0's overrides. `check_rank_replicas` checks that the
signs and dense `s0` the writer copies to both ranks are bit-identical (run where both files are).

`build_decoder_tensors` builds, per matrix, one expert-ordered byte stream and an `[E,3]` offset
table (16-byte aligned). It refuses a payload whose shapes, rates or expert ids do not cover every
expert exactly once, so no part of a stream is left unwritten. The gain is already folded into
`s0`; the loader never multiplies by it (`GAIN_APPLIED_BY_LOADER = False`). On the Mac this is
checked on headers and synthetic payloads. Real payload values are checked on the head in
W3-20/W3-21.

## Provenance map (W1-8)

Rules, in order:

1. The base headers must equal the pinned base index `weight_map` exactly: same names, same shard
   files. A missing, extra or moved base tensor fails.
2. Routed experts come only from the NPK2 rank files.
3. A rank-0 override wins over the base. When an override replaces an FP8 weight, the base scale
   it came with is marked superseded (`wq_a`, `indexer.wq_b`, `engram.wkv`, and every dense role).
4. `final_norm` maps to the base `norm.weight`. A base role with no override is an error.
5. Everything else is served from the base. The draft bank, when given, must be exactly its six
   BF16 tensors.
6. The trainable inventory, when given, must be exactly the expected 830 tensors (names, dtypes,
   shapes, layers). Each weight must match its exported counterpart (element count for the dense
   masters, since `wo_a` is kept grouped as `[8,1024,4096]`; exact shape for parameters).
7. Duplicate, unused, missing or wrong-shape tensors fail. `check_complete` runs inside `build`.

`build` trusts the header data it is given; the tests use it with edited copies. The trusted entry
point is `build_pinned`: it reads the two header files, the conversion index and the base index,
checks each SHA-256 against the pinned values (the same as the lock; a test checks this), and only
then builds. That is what ties every base shape and dtype to the pinned checkpoint.

Result on the real headers: 8287 served tensors (NPK2 4406, rank-0 overrides 1151, base 2724,
drafter 6) and 93361 superseded base tensors. 430 trainable tensors are paired for a later value
cross-check. Dtype notes: 280 dense weights use 1x32 MXFP8 row blocks (the recipe expects 32x32;
see W3-16), 169 BF16→F32 params, 50 F8_E4M3→BF16.

## Loader and export gate (W1-10)

- The stock recipe resolver looks only for `trellismx_tp2/`. Pointed at this snapshot it would
  return nothing and the recipe would load the MXFP4 experts with no error. The kit patch
  (`patches/recipes/0001-…`) adds `_refuse_npk2_snapshot` and calls it in two places: in the
  resolver right after its "no snapshot" return (before the world-size return), and in the weight
  loader's constructor, which a caller can reach with an explicit `trellismx_source` that skips the
  resolver. A failed import of the NPK2 package also stops the load.
- `detect_npk2_snapshot` fires on any marker: an HF-layout file or folder, an export-root
  `manifest.json` that names the NPK2 codec, or any rank file whose metadata names it (every rank
  file is read, not only the first). Partial snapshots count. An unreadable or malformed
  export-root manifest, or an unreadable rank file, stops the load instead of reading as "no marker".
- Ignition loads only modules under bound roots, so the package sits under `hyperflare_recipes`.
- `resolve_npk2_source` checks the lock, the manifest, every size, the hashes of the selected
  ranks (default both), and every header through the schema adapter. It records which ranks were
  hashed. `load_layer_rank` refuses a rank that was not hashed. The trained overrides live in the
  rank-0 files and both hosts need them, so the rank-1 host hashes rank 0 too (about 85 GiB of
  reading), until wave 3 decides whether a separately hashed override file is worth building.
- `check_export_gate` collects every failure: TP2, DCP 1, two hosts, a GB10 device (12, 1) (an
  unknown device fails too), a non-negative draft depth with MTP-only graphs, no tiered expert
  offload, and the `s0_dense` and adapter budgets. It resolves the native kernel symbols itself
  from `REQUIRED_KERNELS`; callers cannot pass their own list. That list is empty until wave 2
  registers the ported kernels (W2-14), so the gate refuses every export today. A PyTorch
  reference kernel never satisfies it.

## Drafter (W1-11)

What the files and the training code show:

- DeepSeek-V4.1's `mtp.0..2` tensors are the DSpark block drafter (noise token 128799, target
  layers 37–39, one parallel pass, Markov head). There is no sequential MTP layer.
- The adapter bank was trained without any MTP core (step input `h + embed(token)`, head without a
  final norm). Its own receipt reports 1.345 tokens per step and `meets_target_floor: false`.
- The model card's live run reached about 2.6 tokens per step from the native `mtp` source.
- `adapter_model.safetensors` is a PEFT copy of the same bank; its `main_proj` adapter is a byte
  copy of step 1.

Decision: serve stock `dspark`, MTP-only. The per-step hidden adapter is an optional arm, off by
default, applied per block slot before the vocabulary head. Flare sizes the DSpark block from the
draft depth (the config's `dspark_block_size` of 5 is not passed), so the default block has 7
slots, one per trained step; slots past step 7 get no adapter. The `pre_mtp0` tap adapter has no
attachment point in DSpark and is refused.

The bank loader checks the adapter manifest against its pinned SHA-256 (which pins the other three
files through their listed hashes), requires exactly those three files, checks the PEFT config, the
bank metadata, shapes, dtypes and the 15 MiB budget, and compares the PEFT copy bit for bit. Its
reference math follows the training code's dtype path and matches the author's own module bit for
bit, for both banks, in BF16 and FP32.

Measurement, not assumption: proposal-logit parity in W3-21, acceptance A/B in W4-12. Two stronger
options go into W4-12:

- Fine-tune the DSpark drafter itself (`mtp.0..2`) on served-model outputs. A 2x Spark run of this
  reported +3–6% accepted tokens per step. The author's OPD/QAD dataset
  (`brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset@378c61d2`) is available for
  this and for retraining the adapter bank against the real DSpark core.
- Probabilistic draft verification at temperature 1.

## What waits for later waves

- Wave 2: the NPK2 decode and prefill kernels for `sm_121a`, registered in `REQUIRED_KERNELS`
  with their build identity (W2-14). Shared-memory limits differ from the RTX PRO 6000; the W2-5
  probes measure them before the kernels are sized. Three details to freeze from the training code:
  the rotation order (signs applied after the Hadamard transform on the FC1 input and the
  intermediate), the sidecar's orientation and its place before the all-reduce, and the dense
  precision (keep the trained 1x32 scale blocks and their row scales).
- Wave 3: the GB10 export is built with Flare itself (`ignition export`, `join`). Install the
  overlay on the head (W3-22) and re-run the tests there, including a real import of the patched
  recipe. Bind the 1x32 dense scales (W3-16). Run `check_rank_replicas` and the payload validator
  on the real files (W3-20). Add the hidden-adapter glue in the recipe's `dspark.py` only if the
  arm is chosen.
- Upstream items to carry: recipes #516 with Flare #1179 for #515; Flare #1408 for #1387.

## Running the tests

```bash
uv sync
DSV41_INPUTS=/path/to/inputs-isolated uv run pytest -q
```

Without `DSV41_INPUTS` (default `../inputs-isolated`) the 36 tests that need the real headers,
metadata or adapter files skip. The installer tests (6) need the hyperflare-recipes clone next to
the kit's folder, and the parity test needs the TrellisMX-v2 clone (`DSV41_TRELLISMX` overrides its
path) at the pinned commit with no local changes under `qad/`; each skips without its clone. With
nothing present, 69 tests run.
