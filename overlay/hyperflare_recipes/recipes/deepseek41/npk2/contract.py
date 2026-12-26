# SPDX-License-Identifier: Apache-2.0
"""Frozen contract of the TrellisMX v2 (procedural NPK2) checkpoint this kit serves.

Every constant here is taken from the pinned inputs (HF ``main`` ``a80196e8``: ``npk2_lock.json``,
``trellismx_v2_manifest.json`` and the 80 rank-file headers). A checkpoint that disagrees with any
of them is rejected, never adapted.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SCHEMA = "trellismx.v2.procedural-npk2.v3"
CODEC = "procedural-npk2"
VARIANT = "utcvq2-direct-u4096"
LAYOUT = "trle-v1"
BIT_MODE = "direct"
M_CONST = 0x61C86A4D
C_CONST = 0x85EBCA6B
LOCK_SHA256 = "e98d8de3a31d5f7a3f8fbc59a99adc633bf8382227bb7ff79c462e0300073f25"
STUDENT_MANIFEST_SHA256 = "c16d6220a1a8224b5154b584d7b2feec5dc32541365da18684e6f22a3ae97480"
QAD_STAGE = "wave2_student_opd"

RATES = ("r20", "r25", "r30", "r35", "r40")
RATE_CODE = {r: i for i, r in enumerate(RATES)}
TILE_BYTES = {"r20": 64, "r25": 80, "r30": 96, "r35": 112, "r40": 128}
TILE_WEIGHTS = 256
GAINS = {"r20": 15.0317, "r25": 16.1652, "r30": 17.0393, "r35": 18.0824, "r40": 18.326}
MATRICES = ("gate", "up", "down")

# DeepSeek-V4.1-Flash-1214 geometry and the shipped TP2 split.
NUM_LAYERS = 40
NUM_EXPERTS = 384
HIDDEN = 5120
INTERMEDIATE = 2304
TP = 2
INTERMEDIATE_PER_RANK = INTERMEDIATE // TP
HADAMARD_HIDDEN = 512
HADAMARD_INTER = 128
SIDECAR_RANK = 64
# Layer-dependent modules (base config.json: kv_source_layer_ids, index_source_layer_ids,
# engram_layer_ids). The trained rank-0 overrides follow the same layout.
KV_SOURCE_LAYERS = (2, 8, 14, 20)
INDEX_SOURCE_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
ENGRAM_LAYERS = (1, 14)
TILE_SHAPE = "4x64"

# The loader never multiplies by a rate gain: the trained s0 already carries it (lock law).
GAIN_APPLIED_BY_LOADER = False

# Budgets from the export plan, re-checked by the export gate.
S0_DENSE_MAX_BYTES = 5 * 1024 * 1024
MTP_D_MAX_BYTES = 15 * 1024 * 1024


def canonical_sha256(doc: Mapping[str, Any], *, drop: str) -> str:
    """SHA-256 of the JSON body without its self-digest field (sorted keys, compact separators)."""
    body = {k: v for k, v in doc.items() if k != drop}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class ContractError(ValueError):
    """The checkpoint does not match the frozen NPK2 contract."""


def matrix_tiles(matrix: str, tp: int = TP) -> int:
    """Tiles per expert matrix on one rank: rows * cols / 256 (gate/up: I_local x H, down: H x I_local)."""
    if matrix not in MATRICES:
        raise ContractError(f"unknown matrix {matrix!r}")
    return (INTERMEDIATE // tp) * HIDDEN // TILE_WEIGHTS


def s0_width(matrix: str, tp: int = TP) -> int:
    return INTERMEDIATE // tp if matrix in ("gate", "up") else HIDDEN


def validate_lock(lock: Mapping[str, Any]) -> str:
    """Check ``npk2_lock.json`` against the frozen constants; return its canonical digest."""
    digest = canonical_sha256(lock, drop="lock_sha256")
    if digest != LOCK_SHA256 or lock.get("lock_sha256") != LOCK_SHA256:
        raise ContractError(f"npk2 lock digest {digest} != {LOCK_SHA256}")
    want = {"schema_version": SCHEMA, "codec_name": CODEC, "codec_variant": VARIANT,
            "layout_version": LAYOUT, "bit_mode": BIT_MODE, "lock_status": "locked"}
    for k, v in want.items():
        if lock.get(k) != v:
            raise ContractError(f"npk2 lock {k}={lock.get(k)!r}, expected {v!r}")
    if int(lock["m_const"]) != M_CONST or int(lock["c_const"]) != C_CONST:
        raise ContractError("npk2 lock hash constants differ")
    if {r: int(b) for r, b in lock["tile_bytes"].items()} != TILE_BYTES:
        raise ContractError("npk2 lock tile bytes differ")
    return digest


@dataclass(frozen=True)
class ManifestFile:
    layer: int
    rank: int
    path: str
    size: int
    sha256: str


def validate_manifest(manifest: Mapping[str, Any]) -> tuple[ManifestFile, ...]:
    """Check ``trellismx_v2_manifest.json`` and return its 80 rank-file entries in (layer, rank) order."""
    digest = canonical_sha256(manifest, drop="manifest_sha256")
    if digest != STUDENT_MANIFEST_SHA256 or manifest.get("manifest_sha256") != STUDENT_MANIFEST_SHA256:
        raise ContractError(f"student manifest digest {digest} != {STUDENT_MANIFEST_SHA256}")
    want = {"schema": SCHEMA, "codec": CODEC, "variant": VARIANT, "bit_mode": BIT_MODE,
            "layout_version": LAYOUT, "lock_sha256": LOCK_SHA256, "n_layers": NUM_LAYERS,
            "n_experts": NUM_EXPERTS, "hidden_size": HIDDEN, "moe_intermediate_size": INTERMEDIATE}
    for k, v in want.items():
        if manifest.get(k) != v:
            raise ContractError(f"manifest {k}={manifest.get(k)!r}, expected {v!r}")
    files: list[ManifestFile] = []
    layers = manifest["layers"]
    if [e["layer"] for e in layers] != list(range(NUM_LAYERS)):
        raise ContractError("manifest layers are not exactly 0..39 in order")
    for entry in layers:
        ranks = entry["ranks"]
        if [r["rank"] for r in ranks] != list(range(TP)):
            raise ContractError(f"layer {entry['layer']}: ranks are not exactly 0..{TP - 1}")
        for r in ranks:
            expect = f"trellismx_v2/tp{TP}/layer-{entry['layer']:03d}-rank-{r['rank']}.safetensors"
            if r["path"] != expect:
                raise ContractError(f"manifest path {r['path']!r} != {expect!r}")
            files.append(ManifestFile(entry["layer"], r["rank"], r["path"], int(r["bytes"]), r["sha256"]))
    return tuple(files)
