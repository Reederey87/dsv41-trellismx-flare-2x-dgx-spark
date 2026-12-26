# SPDX-License-Identifier: Apache-2.0
"""NPK2 snapshot loader and fail-closed export gate for 2x GB10 TP2 (wave 1, W1-10).

The stock recipe's TrellisMX resolver looks for ``trellismx_tp2/`` only. Given this checkpoint
(``trellismx_v2/tp2/``) it finds nothing and silently loads the plain MXFP4 experts instead. This
module is the NPK2 path: it resolves both the HF layout and the export-root layout, verifies the
manifest and every file, and hands per-layer decoder tensors to the recipe. ``detect_npk2_snapshot``
is what the recipe patch calls so that an NPK2 snapshot can never fall through to MXFP4.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from safetensors import safe_open

from . import contract as C
from . import schema as S
from .schema import (
    DecoderTensors,
    RankFileSchema,
    build_decoder_tensors,
    validate_overrides,
    validate_rank_payload,
)

# HF repo layout -> export-root layout the recipe reads (W3-20 maps them; both are accepted here).
LAYOUTS = (
    ("trellismx_v2_manifest.json", "trellismx_v2/tp2"),
    ("manifest.json", "trellismx_tp2"),
)
LOCK_FILE = "npk2_lock.json"
# Any of these at the snapshot root means "this is TrellisMX v2"; only the NPK2 path may serve it.
HF_MARKERS = ("trellismx_v2_manifest.json", LOCK_FILE, "trellismx_v2")


class ExportGateError(RuntimeError):
    """Export refused: a GB10 TP2 NPK2 requirement is not met. Never falls back."""


def _sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _is_npk2_doc(path: Path) -> bool:
    """True if the export-root manifest names NPK2. An unreadable or malformed manifest raises:
    a damaged NPK2 manifest must stop the load, not read as "no marker"."""
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise C.ContractError(f"{path}: unreadable manifest, cannot tell whether it is NPK2: {e}") from e
    if not isinstance(doc, dict):
        raise C.ContractError(f"{path}: manifest is not a JSON object")
    return doc.get("codec") == C.CODEC or doc.get("schema") == C.SCHEMA


def detect_npk2_snapshot(root: str | Path) -> bool:
    """True if ``root`` holds any NPK2 marker; the recipe must then use this loader or stop.

    Markers: an HF-layout file or folder (``HF_MARKERS``); an export-root ``manifest.json`` whose
    codec or schema is NPK2; or any rank file under either layout whose metadata names the NPK2
    codec (every rank file is checked, not just the first). Partial snapshots count: detection
    never needs the lock and manifest together. Unreadable markers raise instead of passing."""
    base = Path(root)
    if any((base / m).exists() for m in HF_MARKERS):
        return True
    if (base / "manifest.json").is_file() and _is_npk2_doc(base / "manifest.json"):
        return True
    for _, d in LAYOUTS:
        for f in sorted((base / d).glob("layer-*-rank-*.safetensors")):
            with safe_open(str(f), framework="pt", device="cpu") as fh:
                if (fh.metadata() or {}).get("codec") == C.CODEC:
                    return True
    return False


@dataclass(frozen=True)
class Npk2Source:
    root: Path
    rank_dir: Path
    files: tuple[C.ManifestFile, ...]
    schemas: dict = field(default_factory=dict)   # (layer, rank) -> RankFileSchema
    total_bytes: int = 0
    verified_ranks: frozenset[int] = frozenset()  # ranks whose files were SHA-256 checked

    def path(self, layer: int, rank: int) -> Path:
        return self.rank_dir / f"layer-{layer:03d}-rank-{rank}.safetensors"

    @property
    def manifest_sha256(self) -> str:
        return C.STUDENT_MANIFEST_SHA256


def resolve_npk2_source(root: str | Path, *, verify_hashes: bool = True, hash_ranks: Iterable[int] | None = None) -> Npk2Source:
    """Validate lock, manifest, file sizes, SHA-256 of the selected ranks, and every header.

    ``hash_ranks`` (default: both) selects the ranks to hash. Only hashed ranks can be loaded later,
    and the trained overrides live in the rank-0 files, so a rank-1 host must hash rank 0 as well
    (or, from wave 3, a separately hashed override file). ``verify_hashes=False`` gives a metadata
    view that can be inspected but never loaded."""
    base = Path(root).expanduser().resolve()
    for manifest_name, rank_rel in LAYOUTS:
        if (base / manifest_name).is_file():
            break
    else:
        raise C.ContractError(f"{base}: no NPK2 manifest ({', '.join(m for m, _ in LAYOUTS)})")
    C.validate_lock(json.loads((base / LOCK_FILE).read_text()))
    files = C.validate_manifest(json.loads((base / manifest_name).read_text()))
    rank_dir = base / rank_rel
    ranks = frozenset(range(C.TP) if hash_ranks is None else hash_ranks) if verify_hashes else frozenset()
    if verify_hashes and (not ranks or not ranks <= set(range(C.TP))):
        raise C.ContractError(f"hash_ranks must be a non-empty subset of {list(range(C.TP))}, got {sorted(ranks)}")
    schemas = {}
    total = 0
    for f in files:
        p = rank_dir / Path(f.path).name
        if not p.is_file():
            raise C.ContractError(f"missing rank file {p}")
        if p.stat().st_size != f.size:
            raise C.ContractError(f"{p}: size {p.stat().st_size} != manifest {f.size}")
        if f.rank in ranks and _sha256(p) != f.sha256:
            raise C.ContractError(f"{p}: sha256 differs from the manifest")
        with safe_open(str(p), framework="pt", device="cpu") as fh:
            header = {k: {"dtype": _dtype_name(fh.get_slice(k).get_dtype()), "shape": list(fh.get_slice(k).get_shape())}
                      for k in fh.keys()}  # noqa: SIM118 (safe_open handle, not a dict)
            schemas[(f.layer, f.rank)] = RankFileSchema.from_header(p.name, dict(fh.metadata() or {}), header)
        total += f.size
    return Npk2Source(base, rank_dir, files, schemas, total, ranks)


_SAFE_DTYPES = {"U8": "U8", "I32": "I32", "F16": "F16", "BF16": "BF16", "F32": "F32", "F8_E4M3": "F8_E4M3"}


def _dtype_name(name: str) -> str:
    if name not in _SAFE_DTYPES:
        raise C.ContractError(f"unexpected safetensors dtype {name}")
    return _SAFE_DTYPES[name]


def load_layer_rank(source: Npk2Source, layer: int, rank: int) -> tuple[DecoderTensors, dict]:
    """Read one rank file (validated, always) and return its decoder tensors plus the layer's trained
    overrides. The overrides come from the rank-0 file for every rank: both hosts need them."""
    for r in {rank, 0}:
        if r not in source.verified_ranks:
            raise C.ContractError(f"rank {r} files were not hash-verified; resolve with hash_ranks including {r}")
    schema = source.schemas[(layer, rank)]
    with safe_open(str(source.path(layer, rank)), framework="pt", device="cpu") as fh:
        get = fh.get_tensor
        validate_rank_payload(schema, get)  # on rank 0 this also checks the overrides
        dec = build_decoder_tensors(schema, get)
        dense_s0 = {d: get(f"dense.{d}.s0_dense_fp16") for d in S.DENSE_ROWS_COLS}
        if rank == 0:
            overrides = {k: get(k) for k in sorted(schema.tensor_names) if k.startswith("qad.")}
    if rank != 0:
        schema0 = source.schemas[(layer, 0)]
        with safe_open(str(source.path(layer, 0)), framework="pt", device="cpu") as fh:
            validate_overrides(schema0, fh.get_tensor)
            overrides = {k: fh.get_tensor(k) for k in sorted(schema0.tensor_names) if k.startswith("qad.")}
    return dec, {"s0_dense": dense_s0, "overrides": overrides}


@dataclass(frozen=True)
class GateInputs:
    """Everything the export gate decides on; filled from the recipe parameters and the host."""

    tensor_parallel: int
    decode_context_parallel: int
    hosts: int
    sm: tuple[int, int] | None
    draft_depth: int
    mtp_only: bool
    tiered_moe_offload: bool
    s0_dense_bytes: int
    mtp_d_bytes: int = 0


# Symbols ("module:attr") the wave 2 port must provide. The gate imports and resolves them itself;
# callers cannot pass their own list. A PyTorch reference implementation never satisfies them.
# Wave 2 (W2-14) also binds each symbol to its build identity (codec lock, sm_121a, ops).
REQUIRED_KERNELS: tuple[str, ...] = ()
FORBIDDEN_KERNEL_MODULES = ("fi_npk2_custom_op", "npk2_ref_oracle", "reference")


def s0_dense_bytes(source: Npk2Source, rank: int) -> int:
    """This rank's s0_dense footprint, from its validated headers (both ranks carry full rows)."""
    per_layer = sum(rows for rows, _ in S.DENSE_ROWS_COLS.values()) * 2  # fp16; shapes enforced by the schema
    layers = sum(1 for (_, r) in source.schemas if r == rank)
    if layers != C.NUM_LAYERS:
        raise C.ContractError(f"rank {rank} has {layers} validated layers, expected {C.NUM_LAYERS}")
    return per_layer * layers


def _resolve_kernels(required: tuple[str, ...]) -> list[str]:
    problems = []
    if not required:
        return ["no native NPK2 kernel symbols are registered yet (wave 2 port pending)"]
    for sym in required:
        module, _, attr = sym.partition(":")
        if any(f in module for f in FORBIDDEN_KERNEL_MODULES):
            problems.append(f"PyTorch fallback kernel refused: {sym}")
            continue
        try:
            obj = getattr(importlib.import_module(module), attr)
        except (ImportError, AttributeError) as e:
            problems.append(f"native kernel symbol {sym} does not resolve: {e}")
            continue
        if not callable(obj):
            problems.append(f"native kernel symbol {sym} is not callable")
    return problems


def _config_problems(g: GateInputs) -> list[str]:
    """Configuration checks only (no kernels); kept separate so they can be tested today."""
    problems = []
    if g.tensor_parallel != C.TP:
        problems.append(f"tensor parallel {g.tensor_parallel} != {C.TP} (the shipped split; resharding is not ported)")
    if g.decode_context_parallel != 1:
        problems.append("DCP must be 1 on GB10 + RoCE")
    if g.hosts != 2:
        problems.append(f"hosts {g.hosts} != 2")
    if g.sm != (12, 1):  # unknown (None) fails too: the gate never passes without seeing the device
        problems.append(f"SM {g.sm} is not GB10 (12, 1); sm_120 cores do not load on sm_121")
    if g.draft_depth < 0:
        problems.append("draft depth must be >= 0")
    if g.draft_depth > 0 and not g.mtp_only:
        problems.append("positive draft depth requires MTP-only graphs")
    if g.tiered_moe_offload:
        problems.append("tiered MoE host offload is not allowed (all experts resident)")
    if not 0 < g.s0_dense_bytes < C.S0_DENSE_MAX_BYTES:
        problems.append(f"s0_dense {g.s0_dense_bytes} B outside (0, {C.S0_DENSE_MAX_BYTES}) B")
    if not 0 <= g.mtp_d_bytes < C.MTP_D_MAX_BYTES:
        problems.append(f"MTP-D bank {g.mtp_d_bytes} B outside [0, {C.MTP_D_MAX_BYTES}) B")
    return problems


def check_export_gate(g: GateInputs) -> None:
    """Refuse the export unless every GB10 TP2 cluster requirement holds and every registered native
    kernel resolves. Collects all failures. Refuses everything until wave 2 registers kernels."""
    problems = _config_problems(g) + _resolve_kernels(REQUIRED_KERNELS)
    if problems:
        raise ExportGateError("; ".join(problems))
