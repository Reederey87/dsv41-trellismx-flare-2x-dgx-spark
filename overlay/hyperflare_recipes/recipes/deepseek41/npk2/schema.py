# SPDX-License-Identifier: Apache-2.0
"""Schema adapter: shipped QAD rank files -> the NPK2 decoder contract (wave 1, W1-9).

The shipped rank files (``trellismx_v2/tp2/layer-LLL-rank-R.safetensors``) were written by the
author's QAD exporter, not by the v3 PTQ writer the published plans describe. They group experts by
rate (``r25.gate.expert_ids`` / ``.trellis`` / ``.s0_fp16``), carry per-expert ``down_in_signs``,
a rank-sharded rank-64 sidecar, per-row ``s0_dense`` for the dense MXFP8 weights, and (rank 0 only)
the trained ``qad.dense.*`` / ``qad.param.*`` overrides. There are no per-tensor hashes inside; the
file SHA-256 from the manifest is the integrity anchor.

Three levels of checking:
- ``RankFileSchema.from_header``: metadata and tensor names, dtypes and shapes (no payload; runs
  on the Mac from range-fetched headers).
- ``validate_rank_payload``: values (expert ids, rates, scales, signs, gain law) - runs on spark1
  over all 80 files before export (W3-20), and here on synthetic tensors.
- ``build_decoder_tensors``: the per-rank tensors the GB10 decode kernel binds: rates ``[E, 3]``,
  one flat byte stream per matrix with ``int64 [E, 3]`` offsets rebased to 0, ``s0`` scattered to
  expert order.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import torch

from . import contract as C

_DTYPE = {"U8": torch.uint8, "I32": torch.int32, "F16": torch.float16, "BF16": torch.bfloat16,
          "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn}

DENSE_ROWS_COLS = {
    "attn.wq_b": (32768, 1280),
    "attn.wkv": (512, 5120),
    "attn.wo_a": (8192, 4096),
    "attn.wo_b": (5120, 8192),
    "ffn.shared_experts.w1": (2304, 5120),
    "ffn.shared_experts.w2": (5120, 2304),
    "ffn.shared_experts.w3": (2304, 5120),
}
MX_BLOCK = 32  # qad.dense scales are [rows, cols / 32] (1x32 blocks), unlike the base's 32x32 blocks

# Trained non-MXFP8 parameters on rank 0: name -> (dtype, shape). Optional ones depend on the layer.
QAD_PARAMS_ALWAYS = {
    "attn_norm.weight": ("F32", [5120]),
    "ffn_norm.weight": ("F32", [5120]),
    "attn.q_norm.weight": ("F32", [1280]),
    "attn.kv_norm.weight": ("F32", [512]),
    "attn.attn_sink": ("F32", [64]),
    "attn.wq_a.weight": ("BF16", [1280, 5120]),
    "hc_attn_fn": ("F32", [24, 20480]), "hc_attn_base": ("F32", [24]), "hc_attn_scale": ("F32", [3]),
    "hc_ffn_fn": ("F32", [24, 20480]), "hc_ffn_base": ("F32", [24]), "hc_ffn_scale": ("F32", [3]),
    "ffn.gate.weight": ("BF16", [384, 5120]),
    "ffn.gate.bias": ("F32", [384]),
}
QAD_PARAMS_OPTIONAL = {
    "attn.indexer.wq_b.weight": ("BF16", [4096, 1280]),
    "attn.indexer.weights_proj.weight": ("BF16", [32, 5120]),
    "attn.indexer.wk.weight": ("BF16", [128, 512]),
    "attn.indexer.k_norm.weight": ("F32", [128]),
    "engram.wkv.weight": ("BF16", [25600, 6144]),
    "engram.q_weight": ("F32", [4, 5120]),
    "engram.k_weight": ("F32", [4, 5120]),
    "final_norm.weight": ("F32", [5120]),
}
# The layers on which each optional parameter must appear (and nowhere else).
QAD_PARAM_LAYERS = {
    "attn.indexer.wq_b.weight": C.INDEX_SOURCE_LAYERS,
    "attn.indexer.weights_proj.weight": C.INDEX_SOURCE_LAYERS,
    "attn.indexer.wk.weight": C.KV_SOURCE_LAYERS,
    "attn.indexer.k_norm.weight": C.KV_SOURCE_LAYERS,
    "engram.wkv.weight": C.ENGRAM_LAYERS,
    "engram.q_weight": C.ENGRAM_LAYERS,
    "engram.k_weight": C.ENGRAM_LAYERS,
    "final_norm.weight": (C.NUM_LAYERS - 1,),
}
assert set(QAD_PARAM_LAYERS) == set(QAD_PARAMS_OPTIONAL)

_GROUP_RE = re.compile(r"^(r\d\d)\.(gate|up|down)\.(expert_ids|trellis|s0_fp16)$")
_FILE_RE = re.compile(r"layer-(\d{3})-rank-(\d+)\.safetensors$")


class SchemaError(C.ContractError):
    """A rank file does not match the shipped NPK2 schema."""


def _expected_metadata(layer: int, rank: int) -> dict[str, str]:
    return {
        "schema": C.SCHEMA, "schema_version": C.SCHEMA, "display_name": "TrellisMX v2 (procedural NPK 2.0)",
        "codec": C.CODEC, "codec_name": C.CODEC, "variant": C.VARIANT, "codec_variant": C.VARIANT,
        "bit_mode": C.BIT_MODE, "bit_mode_int": "0", "m_const": f"0x{C.M_CONST:08X}",
        "c_const": f"0x{C.C_CONST:08X}", "layout_version": C.LAYOUT, "lock_sha256": C.LOCK_SHA256,
        "tile_shape": C.TILE_SHAPE, "s0_dtype": "float16", "gain_absorbed_in_s0": "true",
        "gain_law": "absorbed-in-s0-fp16", "layer": str(layer), "rank": str(rank), "world_size": str(C.TP),
        "hidden": str(C.HIDDEN), "intermediate_per_rank": str(C.INTERMEDIATE_PER_RANK),
        "hadamard_hidden": str(C.HADAMARD_HIDDEN), "hadamard_inter": str(C.HADAMARD_INTER),
        "n_experts": str(C.NUM_EXPERTS), "qad_stage": C.QAD_STAGE, "zero_reencode_export": "true",
    }


@dataclass(frozen=True)
class RateGroup:
    rate: str
    matrix: str
    count: int

    @property
    def prefix(self) -> str:
        return f"{self.rate}.{self.matrix}"


@dataclass(frozen=True)
class RankFileSchema:
    """Header-validated view of one rank file."""

    layer: int
    rank: int
    groups: tuple[RateGroup, ...]
    qad_dense: tuple[str, ...] = ()
    qad_params: tuple[str, ...] = ()
    tensor_names: frozenset[str] = field(default_factory=frozenset)

    def groups_for(self, matrix: str) -> tuple[RateGroup, ...]:
        return tuple(g for g in self.groups if g.matrix == matrix)

    def rate_counts(self) -> dict[str, dict[str, int]]:
        return {m: {g.rate: g.count for g in self.groups_for(m)} for m in C.MATRICES}

    @classmethod
    def from_header(cls, name: str, metadata: Mapping[str, str], tensors: Mapping[str, Mapping]) -> RankFileSchema:
        m = _FILE_RE.search(name)
        if not m:
            raise SchemaError(f"{name}: not a layer-LLL-rank-R.safetensors file")
        layer, rank = int(m.group(1)), int(m.group(2))
        if not (0 <= layer < C.NUM_LAYERS and 0 <= rank < C.TP):
            raise SchemaError(f"{name}: layer/rank out of range")

        want_meta = _expected_metadata(layer, rank)
        extra = set(metadata) - set(want_meta) - {"gains_info_json"}
        missing = set(want_meta) - set(metadata)
        if extra or missing:
            raise SchemaError(f"{name}: metadata keys unexpected={sorted(extra)} missing={sorted(missing)}")
        for k, v in want_meta.items():
            if metadata[k] != v:
                raise SchemaError(f"{name}: metadata {k}={metadata[k]!r}, expected {v!r}")
        if json.loads(metadata.get("gains_info_json", "null")) != C.GAINS:
            raise SchemaError(f"{name}: gains_info_json differs from the lock gains")

        def need(key: str, dtype: str, shape: list[int]) -> None:
            t = tensors.get(key)
            if t is None:
                raise SchemaError(f"{name}: missing tensor {key}")
            if t["dtype"] != dtype or list(t["shape"]) != shape:
                raise SchemaError(f"{name}: {key} is {t['dtype']}{t['shape']}, expected {dtype}{shape}")

        seen: set[str] = set()
        common = {
            "expert_rates_u8": ("U8", [C.NUM_EXPERTS, 3]),
            "gate_up_suh_fp16": ("F16", [C.HIDDEN]),
            "down_svh_fp16": ("F16", [C.HIDDEN]),
            "down_in_signs_fp16": ("F16", [C.NUM_EXPERTS, C.INTERMEDIATE_PER_RANK]),
            "moe_sidecar.u_bf16": ("BF16", [C.HIDDEN, C.SIDECAR_RANK // C.TP]),
            "moe_sidecar.v_bf16": ("BF16", [C.HIDDEN, C.SIDECAR_RANK // C.TP]),
            **{f"dense.{d}.s0_dense_fp16": ("F16", [rc[0]]) for d, rc in DENSE_ROWS_COLS.items()},
        }
        for key, (dt, shape) in common.items():
            need(key, dt, shape)
            seen.add(key)

        # Rate groups: every present group has all three tensors with one shared count.
        counts: dict[tuple[str, str], int] = {}
        for key in tensors:
            g = _GROUP_RE.match(key)
            if not g:
                continue
            rate, matrix, kind = g.groups()
            if rate not in C.RATES:
                raise SchemaError(f"{name}: unknown rate {rate}")
            c = int(tensors[key]["shape"][0])
            if counts.setdefault((rate, matrix), c) != c or c < 1:
                raise SchemaError(f"{name}: inconsistent count for {rate}.{matrix}")
        groups = []
        for (rate, matrix), c in sorted(counts.items(), key=lambda x: (C.MATRICES.index(x[0][1]), x[0][0])):
            p = f"{rate}.{matrix}"
            need(f"{p}.expert_ids", "I32", [c])
            need(f"{p}.trellis", "U8", [c, C.matrix_tiles(matrix), C.TILE_BYTES[rate]])
            need(f"{p}.s0_fp16", "F16", [c, C.s0_width(matrix)])
            seen |= {f"{p}.expert_ids", f"{p}.trellis", f"{p}.s0_fp16"}
            groups.append(RateGroup(rate, matrix, c))
        for matrix in C.MATRICES:
            total = sum(g.count for g in groups if g.matrix == matrix)
            if total != C.NUM_EXPERTS:
                raise SchemaError(f"{name}: {matrix} rate groups cover {total} experts, expected {C.NUM_EXPERTS}")

        dense, params = [], []
        for key in tensors:
            if not key.startswith("qad."):
                continue
            if rank != 0:
                raise SchemaError(f"{name}: trained override {key} found on rank {rank}; only rank 0 carries them")
            if key.startswith("qad.dense."):
                body = key[len("qad.dense."):]
                d, _, kind = body.rpartition(".")
                if d not in DENSE_ROWS_COLS or kind not in ("weight_fp8", "scale_e8m0"):
                    raise SchemaError(f"{name}: unknown dense override {key}")
                rows, cols = DENSE_ROWS_COLS[d]
                if kind == "weight_fp8":
                    need(key, "F8_E4M3", [rows, cols])
                    dense.append(d)
                else:
                    need(key, "U8", [rows, cols // MX_BLOCK])
            else:
                p = key[len("qad.param."):] if key.startswith("qad.param.") else None
                spec = QAD_PARAMS_ALWAYS.get(p) or QAD_PARAMS_OPTIONAL.get(p) if p else None
                if spec is None:
                    raise SchemaError(f"{name}: unknown trained parameter {key}")
                need(key, *spec)
                params.append(p)
            seen.add(key)
        if rank == 0:
            if sorted(dense) != sorted(DENSE_ROWS_COLS):
                raise SchemaError(f"{name}: rank 0 must carry all 7 trained dense weights, has {sorted(dense)}")
            for d in dense:
                if f"qad.dense.{d}.scale_e8m0" not in tensors:
                    raise SchemaError(f"{name}: qad.dense.{d} has no scale")
            absent = set(QAD_PARAMS_ALWAYS) - set(params)
            if absent:
                raise SchemaError(f"{name}: rank 0 is missing trained parameters {sorted(absent)}")
            for p, layers in QAD_PARAM_LAYERS.items():
                if (p in params) != (layer in layers):
                    raise SchemaError(f"{name}: trained parameter {p} must appear exactly on layers {list(layers)}")

        unused = set(tensors) - seen
        if unused:
            raise SchemaError(f"{name}: unexpected tensors {sorted(unused)[:6]}")
        return cls(layer, rank, tuple(groups), tuple(sorted(dense)), tuple(sorted(params)), frozenset(tensors))


GetTensor = Callable[[str], torch.Tensor]

FP16_MIN_NORMAL = 2.0 ** -14


def _positive_normal(t: torch.Tensor, label: str) -> None:
    f = t.float()
    if not torch.isfinite(f).all():
        raise SchemaError(f"{label}: non-finite value")
    if not (f >= FP16_MIN_NORMAL).all():
        raise SchemaError(f"{label}: zero, negative or subnormal value (min {float(f.min()):.3e})")


def _signs(t: torch.Tensor, label: str) -> None:
    if not (t.float().abs() == 1.0).all():
        raise SchemaError(f"{label}: expected a +/-1 sign vector")


def _expert_ids(get: GetTensor, g, label: str) -> torch.Tensor:
    """The group's expert ids as int64, after checking the stored dtype and shape (int32 [count])."""
    ids = get(f"{g.prefix}.expert_ids")
    if ids.dtype != torch.int32 or list(ids.shape) != [g.count]:
        raise SchemaError(f"{label}: {g.prefix}.expert_ids must be int32 [{g.count}]")
    return ids.to(torch.int64)


def validate_overrides(schema: RankFileSchema, get: GetTensor) -> None:
    """Value checks for the trained overrides (``qad.*``, rank 0 only). Both ranks consume them, so
    the loader runs this on the rank-0 handle it reads them from, whatever rank it is loading."""
    label = f"layer {schema.layer} rank {schema.rank}"
    for d in schema.qad_dense:
        w = get(f"qad.dense.{d}.weight_fp8").view(torch.uint8)
        if ((w & 0x7F) == 0x7F).any():
            raise SchemaError(f"{label}: qad.dense.{d}.weight_fp8 holds NaN codes")
        if (get(f"qad.dense.{d}.scale_e8m0") == 0xFF).any():
            raise SchemaError(f"{label}: qad.dense.{d}.scale_e8m0 holds the NaN code 0xFF")
    for p in schema.qad_params:
        if not torch.isfinite(get(f"qad.param.{p}").float()).all():
            raise SchemaError(f"{label}: qad.param.{p} non-finite")


def validate_rank_payload(schema: RankFileSchema, get: GetTensor) -> dict:
    """Value checks for one rank file. Returns a small receipt; raises ``SchemaError`` on any failure."""
    label = f"layer {schema.layer} rank {schema.rank}"
    rates = get("expert_rates_u8")
    if rates.dtype != torch.uint8 or not (rates < len(C.RATES)).all():
        raise SchemaError(f"{label}: expert_rates_u8 has a code outside 0..4")
    for mi, matrix in enumerate(C.MATRICES):
        owner = torch.full((C.NUM_EXPERTS,), -1, dtype=torch.int64)
        for g in schema.groups_for(matrix):
            ids = _expert_ids(get, g, label)
            if (ids < 0).any() or (ids >= C.NUM_EXPERTS).any():
                raise SchemaError(f"{label}: {g.prefix}.expert_ids out of range")
            if ids.numel() > 1 and not (ids[1:] > ids[:-1]).all():
                raise SchemaError(f"{label}: {g.prefix}.expert_ids not strictly ascending")
            if (owner[ids] != -1).any():
                raise SchemaError(f"{label}: {g.prefix} repeats an expert claimed by another rate")
            owner[ids] = C.RATE_CODE[g.rate]
            if not (rates[ids, mi].to(torch.int64) == C.RATE_CODE[g.rate]).all():
                raise SchemaError(f"{label}: {g.prefix} disagrees with expert_rates_u8 column {mi}")
            _positive_normal(get(f"{g.prefix}.s0_fp16"), f"{label} {g.prefix}.s0_fp16")
        if (owner < 0).any():
            raise SchemaError(f"{label}: {matrix} misses experts {torch.nonzero(owner < 0).flatten()[:8].tolist()}")
    for key in ("gate_up_suh_fp16", "down_svh_fp16", "down_in_signs_fp16"):
        _signs(get(key), f"{label} {key}")
    for key in ("moe_sidecar.u_bf16", "moe_sidecar.v_bf16"):
        if not torch.isfinite(get(key).float()).all():
            raise SchemaError(f"{label}: {key} non-finite")
    for d in DENSE_ROWS_COLS:
        _positive_normal(get(f"dense.{d}.s0_dense_fp16"), f"{label} dense.{d}.s0_dense_fp16")
    validate_overrides(schema, get)
    return {"layer": schema.layer, "rank": schema.rank, "rate_counts": schema.rate_counts(),
            "gain_applied_by_loader": C.GAIN_APPLIED_BY_LOADER}


@dataclass(frozen=True)
class DecoderTensors:
    """What the GB10 NPK2 decode kernel binds for one (layer, rank). CPU tensors; the recipe copies
    them into persistent storage (``storage_offset == 0``)."""

    rates_u8: torch.Tensor            # [E, 3] uint8, codes 0..4 for r20..r40
    streams: tuple[torch.Tensor, ...]  # 3 x flat uint8, experts in id order, gate/up/down
    offsets_i64: torch.Tensor          # [E, 3] int64 byte offset of each expert in its matrix stream
    s0_gate: torch.Tensor              # [E, I_local] fp16 (gain already absorbed)
    s0_up: torch.Tensor                # [E, I_local] fp16
    s0_down: torch.Tensor              # [E, H] fp16 (this rank's K-chunk)
    gate_up_suh: torch.Tensor          # [H] fp16 signs
    down_svh: torch.Tensor             # [H] fp16 signs
    down_in_signs: torch.Tensor        # [E, I_local] fp16 signs
    sidecar_u: torch.Tensor            # [H, r_local] bf16
    sidecar_v_t: torch.Tensor          # [H, r_local] bf16 (v stored transposed by the exporter)


def build_decoder_tensors(schema: RankFileSchema, get: GetTensor) -> DecoderTensors:
    """Regroup rate-grouped banks into per-matrix expert-ordered streams. Bit-exact: no re-encode,
    no gain multiply, no dtype change."""
    rates = get("expert_rates_u8").contiguous()
    if rates.dtype != torch.uint8 or list(rates.shape) != [C.NUM_EXPERTS, 3] or not (rates < len(C.RATES)).all():
        raise SchemaError("expert_rates_u8 must be uint8 [E, 3] with codes 0..4")
    offsets = torch.zeros((C.NUM_EXPERTS, 3), dtype=torch.int64)
    streams, s0s = [], []
    for mi, matrix in enumerate(C.MATRICES):
        tiles = C.matrix_tiles(matrix)
        sizes = torch.tensor([tiles * C.TILE_BYTES[C.RATES[int(r)]] for r in rates[:, mi]], dtype=torch.int64)
        offsets[:, mi] = torch.cumsum(sizes, 0) - sizes
        stream = torch.empty(int(sizes.sum()), dtype=torch.uint8)
        s0 = torch.empty((C.NUM_EXPERTS, C.s0_width(matrix)), dtype=torch.float16)
        written = torch.zeros(C.NUM_EXPERTS, dtype=torch.bool)
        for g in schema.groups_for(matrix):
            ids = _expert_ids(get, g, g.prefix)
            bank = get(f"{g.prefix}.trellis")
            s0_g = get(f"{g.prefix}.s0_fp16")
            nbytes = tiles * C.TILE_BYTES[g.rate]
            if (bank.dtype != torch.uint8
                    or list(bank.shape) != [g.count, tiles, C.TILE_BYTES[g.rate]]
                    or s0_g.dtype != torch.float16 or list(s0_g.shape) != [g.count, C.s0_width(matrix)]):
                raise SchemaError(f"{g.prefix}: ids/trellis/s0 shapes or dtypes differ from the header schema")
            for row, e in enumerate(ids.tolist()):
                if not 0 <= e < C.NUM_EXPERTS or written[e] or int(sizes[e]) != nbytes:
                    raise SchemaError(f"{g.prefix}: expert {e} is out of range, repeated, or not rate {g.rate} "
                                      f"in expert_rates_u8")
                written[e] = True
                o = int(offsets[e, mi])
                stream[o:o + nbytes] = bank[row].reshape(-1)
            s0[ids] = s0_g
        if not written.all():
            raise SchemaError(f"{matrix}: experts {torch.nonzero(~written).flatten()[:8].tolist()} have no codes")
        if (offsets[:, mi] % 16).any():
            raise SchemaError("stream offsets must be 16-byte aligned")
        streams.append(stream)
        s0s.append(s0)
    return DecoderTensors(rates, tuple(streams), offsets, s0s[0], s0s[1], s0s[2],
                          get("gate_up_suh_fp16"), get("down_svh_fp16"), get("down_in_signs_fp16"),
                          get("moe_sidecar.u_bf16"), get("moe_sidecar.v_bf16"))


def replicated_tensors() -> tuple[str, ...]:
    """Tensors the QAD writer copies unchanged to both TP ranks (hidden-dim signs, full-row dense s0)."""
    return ("gate_up_suh_fp16", "down_svh_fp16", *(f"dense.{d}.s0_dense_fp16" for d in DENSE_ROWS_COLS))


def check_rank_replicas(layer: int, get_rank0: GetTensor, get_rank1: GetTensor) -> None:
    """Both ranks must carry bit-identical copies of the replicated tensors (run where both files are)."""
    for key in replicated_tensors():
        a, b = get_rank0(key), get_rank1(key)
        if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a.view(torch.int16), b.view(torch.int16)):
            raise SchemaError(f"layer {layer}: {key} differs between rank 0 and rank 1")
