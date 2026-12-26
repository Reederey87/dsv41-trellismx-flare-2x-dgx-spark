# SPDX-License-Identifier: Apache-2.0
"""Tensor provenance map: which file serves every tensor of the NPK2 model (wave 1, W1-8).

Inputs are headers only (name -> dtype/shape): the base checkpoint ``8108c1f4``, the 80 rank
files, the converted trainable checkpoint index and the draft adapter file. Rules:

1. Routed experts of the 40 target layers come only from the NPK2 rank files. Every base
   ``layers.L.ffn.experts.*`` tensor is superseded.
2. Trained overrides on the layer's rank-0 file win over the base tensor of the same role, for both
   ranks (rank 1 reads them from rank 0's file). A base companion that the override makes
   meaningless (a ``.scale`` next to a BF16 override) is marked superseded, never silently loaded.
3. The trainable checkpoint (bf16 masters, EP8-rank-0 ``s0`` slices) never serves a tensor. When
   given, its inventory must be exactly the expected one (names, dtypes, shapes, layers) and every
   weight must have an exported counterpart; it is a cross-check source only.
4. Everything else comes from the base, unchanged (embedding, head, MTP/DSpark, vision, Engram
   tables, compressors, ``gate.bias_vl``). The base inventory must equal the pinned base
   ``model.safetensors.index.json`` weight map exactly (names and shard files), so a missing,
   extra or relocated base tensor fails instead of being served or skipped.
5. Fail closed on any missing, duplicate, unused or mis-shaped tensor. The draft bank, when given,
   must be exactly the six expected tensors.

``build`` trusts the header dicts it is given (tests feed it edited copies). ``build_pinned`` is the
trusted entry point: it reads the evidence files and checks each SHA-256 against ``PINNED_EVIDENCE``
before building, so every base shape and dtype is the pinned one.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from . import contract as C
from .drafter import BANK_SHAPES
from .schema import (
    DENSE_ROWS_COLS,
    MX_BLOCK,
    QAD_PARAM_LAYERS,
    QAD_PARAMS_ALWAYS,
    QAD_PARAMS_OPTIONAL,
    RankFileSchema,
)


class ProvenanceError(C.ContractError):
    """The inputs cannot be mapped one-to-one onto the model."""


# SHA-256 of the evidence files ``build_pinned`` reads, relative to the inputs folder. Equal to the
# ``evidence_sha256`` and base index entries of recipes/inputs.lock.json (a test checks this).
BASE_HEADERS = "headers/base-8108c1f4.json"
TRELLIS_HEADERS = "headers/trellis-main.json"
TRAINABLE_INDEX = "vetted/student_trainable/student_trainable.index.json"
BASE_INDEX = "base-meta/model.safetensors.index.json"
PINNED_EVIDENCE = {
    BASE_HEADERS: "5e556837ed02b6ae984f1f9341220ee4a4c2267a3b3eed312c6a96e093c7c0be",
    TRELLIS_HEADERS: "06864f0287322b39900cd0265424ee9173bffbe2cd6786288aa68eabc2abdc87",
    TRAINABLE_INDEX: "597207c4c807f2b98f3da1b636810b22cd8b9d3361243f3f383ee6714f3c77b4",
    BASE_INDEX: "defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e",
}
DRAFT_FILE = "draft_localspark_v4_mtp7_hsm_hsgd/mtp_d_adapters.safetensors"


@dataclass(frozen=True)
class Entry:
    target: str        # tensor role in base naming (what the recipe loader asks for)
    source: str        # "base" | "rank0" | "npk2" | "draft"
    file: str          # file that serves it
    key: str           # tensor name inside that file
    dtype: str
    shape: tuple[int, ...]
    note: str = ""


@dataclass(frozen=True)
class ProvenanceMap:
    entries: tuple[Entry, ...]
    superseded: tuple[str, ...]          # base tensors deliberately not loaded
    trainable_crosscheck: tuple[tuple[str, str], ...]  # (trainable key, served key) pairs

    def by_target(self) -> dict[str, Entry]:
        return {e.target: e for e in self.entries}

    def summary(self) -> dict:
        return {"entries": len(self.entries), "by_source": dict(Counter(e.source for e in self.entries)),
                "superseded": len(self.superseded), "trainable_crosscheck": len(self.trainable_crosscheck)}

    def to_json(self) -> dict:
        return {"summary": self.summary(), "entries": [asdict(e) for e in self.entries],
                "superseded": list(self.superseded),
                "trainable_crosscheck": [list(p) for p in self.trainable_crosscheck]}


def _rank_path(layer: int, rank: int) -> str:
    return f"trellismx_v2/tp{C.TP}/layer-{layer:03d}-rank-{rank}.safetensors"


# Trained dense role -> base tensor prefix.
_DENSE_BASE = {d: d for d in DENSE_ROWS_COLS}
# Trained param -> base tensor name (relative to layers.L. unless absolute).
_PARAM_BASE = {p: p for p in [*QAD_PARAMS_ALWAYS, *QAD_PARAMS_OPTIONAL] if p != "final_norm.weight"}
_PARAM_BASE["final_norm.weight"] = "/norm.weight"
# Base FP8 tensors whose trained override is BF16/F32: the base scale is meaningless afterwards.
_SCALE_DROPPED = {"attn.wq_a.weight", "attn.indexer.wq_b.weight", "engram.wkv.weight"}


def build(
    base: Mapping[str, Mapping[str, Mapping]],
    rank_headers: Mapping[str, Mapping],
    *,
    base_index: Mapping[str, str],
    trainable: Mapping[str, Mapping] | None = None,
    draft: Mapping[str, Mapping] | None = None,
    draft_file: str = DRAFT_FILE,
) -> ProvenanceMap:
    """``base``: {file: {tensor: {dtype, shape}}}; ``rank_headers``: {path: {metadata, tensors}};
    ``base_index``: the pinned base index ``weight_map`` {tensor: file}; ``trainable``: {name: {dtype,
    shape}} from the converter index; ``draft``: {name: {dtype, shape}}."""
    base_t: dict[str, tuple[str, Mapping]] = {}
    for fname, tensors in base.items():
        for k, v in tensors.items():
            if k in base_t:
                raise ProvenanceError(f"base tensor {k} appears in {base_t[k][0]} and {fname}")
            base_t[k] = (fname, v)
    if not base_index:
        raise ProvenanceError("the pinned base index weight_map is required")
    if set(base_t) != set(base_index):
        raise ProvenanceError(f"base headers vs pinned index: missing {sorted(set(base_index) - set(base_t))[:3]}, "
                              f"extra {sorted(set(base_t) - set(base_index))[:3]}")
    moved = [k for k, (f, _) in base_t.items() if base_index[k] != f]
    if moved:
        raise ProvenanceError(f"base tensors in a different shard than the pinned index: {sorted(moved)[:3]}")

    expected = {_rank_path(layer, r) for layer in range(C.NUM_LAYERS) for r in range(C.TP)}
    if set(rank_headers) != expected:
        raise ProvenanceError(f"rank files: missing {sorted(expected - set(rank_headers))[:3]}, "
                              f"extra {sorted(set(rank_headers) - expected)[:3]}")
    schemas = {p: RankFileSchema.from_header(p, h["metadata"], h["tensors"]) for p, h in rank_headers.items()}

    entries: list[Entry] = []
    superseded: list[str] = []
    claimed: set[str] = set()

    def take_base(name: str) -> None:
        if name not in base_t:
            raise ProvenanceError(f"base tensor {name} missing")
        if name in claimed:
            raise ProvenanceError(f"base tensor {name} claimed twice")
        claimed.add(name)

    def supersede(name: str) -> None:
        take_base(name)
        superseded.append(name)

    for layer in range(C.NUM_LAYERS):
        lp = f"layers.{layer}."
        r0 = _rank_path(layer, 0)
        s0 = schemas[r0]
        t0 = rank_headers[r0]["tensors"]
        # 1. Routed experts: NPK2 only.
        for name in [k for k in base_t if k.startswith(lp + "ffn.experts.")]:
            supersede(name)
        for r in range(C.TP):
            path = _rank_path(layer, r)
            for key in sorted(rank_headers[path]["tensors"]):
                if key.startswith("qad."):
                    continue
                v = rank_headers[path]["tensors"][key]
                entries.append(Entry(f"{lp}npk2.rank{r}.{key}", "npk2", path, key, v["dtype"], tuple(v["shape"])))
        # 2. Trained dense MXFP8 overrides (1x32 scales replace the base 32x32 scales).
        for d in s0.qad_dense:
            rows, cols = DENSE_ROWS_COLS[d]
            bw, bs = f"{lp}{_DENSE_BASE[d]}.weight", f"{lp}{_DENSE_BASE[d]}.scale"
            take_base(bw)
            if list(base_t[bw][1]["shape"]) != [rows, cols] or base_t[bw][1]["dtype"] != "F8_E4M3":
                raise ProvenanceError(f"{bw}: base shape/dtype does not match trained override")
            supersede(bs)
            superseded.append(bw)
            w, s = f"qad.dense.{d}.weight_fp8", f"qad.dense.{d}.scale_e8m0"
            entries.append(Entry(bw, "rank0", r0, w, "F8_E4M3", (rows, cols)))
            entries.append(Entry(bs, "rank0", r0, s, "U8", (rows, cols // MX_BLOCK),
                                 "MXFP8 1x32 row blocks (base used 32x32); recipe must re-pack or bind as-is"))
        # 3. Trained params.
        for p in s0.qad_params:
            target = _PARAM_BASE[p][1:] if _PARAM_BASE[p].startswith("/") else lp + _PARAM_BASE[p]
            take_base(target)
            superseded.append(target)
            if p in _SCALE_DROPPED:
                supersede(target.removesuffix(".weight") + ".scale")
            v = t0[f"qad.param.{p}"]
            bshape = list(base_t[target][1]["shape"])
            if bshape != list(v["shape"]):
                raise ProvenanceError(f"{target}: trained shape {v['shape']} != base {bshape}")
            note = "" if base_t[target][1]["dtype"] == v["dtype"] else f"dtype {base_t[target][1]['dtype']}->{v['dtype']}"
            entries.append(Entry(target, "rank0", r0, f"qad.param.{p}", v["dtype"], tuple(v["shape"]), note))
        # Base tensors of a trained role that the rank file does NOT override are an error:
        for role in QAD_PARAMS_OPTIONAL:
            if role == "final_norm.weight":
                continue
            if lp + role in base_t and role not in s0.qad_params:
                raise ProvenanceError(f"{lp}{role}: base has it but rank 0 carries no trained override")

    # 4. Everything left in the base is served unchanged.
    for name, (fname, v) in sorted(base_t.items()):
        if name in claimed:
            continue
        if re.match(r"layers\.\d+\.", name) and name.split(".")[2] == "ffn" and ".experts." in name:
            raise ProvenanceError(f"{name}: routed expert outside the 40 target layers")
        entries.append(Entry(name, "base", fname, name, v["dtype"], tuple(v["shape"])))
        claimed.add(name)

    # 5. Draft adapters (optional arm; bound to the student manifest by drafter.py).
    if draft is not None:
        got = {k: (v["dtype"], list(v["shape"])) for k, v in draft.items()}
        if got != {k: ("BF16", shape) for k, shape in BANK_SHAPES.items()}:
            raise ProvenanceError(f"draft bank tensors differ from the expected six BF16 tensors: {sorted(got)}")
        for key, v in sorted(draft.items()):
            entries.append(Entry(f"draft.mtp_d.{key}", "draft", draft_file, key, v["dtype"], tuple(v["shape"])))

    targets = Counter(e.target for e in entries)
    dupes = [t for t, n in targets.items() if n > 1]
    if dupes:
        raise ProvenanceError(f"duplicate targets {dupes[:5]}")
    if set(base_t) - claimed:
        raise ProvenanceError(f"unused base tensors {sorted(set(base_t) - claimed)[:5]}")

    pairs = _trainable_pairs(trainable, rank_headers) if trainable is not None else ()
    pmap = ProvenanceMap(tuple(entries), tuple(sorted(set(superseded))), pairs)
    check_complete(pmap)
    return pmap


_TORCH_DTYPE = {"bfloat16": "BF16", "float32": "F32", "int8": "I8"}
EP8_EXPERTS = C.NUM_EXPERTS // 8  # the trainable s0 is the EP8 rank-0 slice


def expected_trainable_inventory() -> dict[str, tuple[str, list[int]]]:
    """Exact {name: (dtype, shape)} the QAD trainer saves (``save_trainable_checkpoint``)."""
    inv: dict[str, tuple[str, list[int]]] = {}
    i_full = C.INTERMEDIATE
    for layer in range(C.NUM_LAYERS):
        lp = f"trainable_params.layers.{layer}."
        for d, (rows, cols) in DENSE_ROWS_COLS.items():
            name = d.replace("ffn.shared_experts.w", "ffn.se_w")
            shape = [8, 1024, 4096] if d == "attn.wo_a" else [rows, cols]  # wo_a is kept grouped by the trainer
            inv[f"{lp}{name}.weight_master"] = ("BF16", shape)
            inv[f"mxfp8_prev_exp.layers.{layer}.{name}"] = ("I8", [rows, cols // MX_BLOCK])
        inv[f"{lp}attn.wq_a.weight"] = ("BF16", [1280, C.HIDDEN])
        inv[f"{lp}ffn.gate.weight"] = ("BF16", [C.NUM_EXPERTS, C.HIDDEN])
        inv[f"{lp}ffn.s0_gate"] = ("F32", [EP8_EXPERTS, i_full])
        inv[f"{lp}ffn.s0_up"] = ("F32", [EP8_EXPERTS, i_full])
        inv[f"{lp}ffn.s0_down_tp"] = ("F32", [EP8_EXPERTS, C.TP, C.HIDDEN])
        for p, layers in QAD_PARAM_LAYERS.items():
            if layer in layers and p != "final_norm.weight":
                inv[f"{lp}{p}"] = QAD_PARAMS_OPTIONAL[p]
        inv[f"router_biases.{layer}"] = ("F32", [C.NUM_EXPERTS])
    return inv


def build_pinned(inputs: str | Path) -> ProvenanceMap:
    """Build the map from the evidence files under ``inputs`` after checking each file's SHA-256
    against ``PINNED_EVIDENCE``. Includes the trainable cross-check and the draft bank."""
    docs = {}
    for rel, sha in PINNED_EVIDENCE.items():
        data = (Path(inputs) / rel).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ProvenanceError(f"{rel}: SHA-256 differs from the pinned evidence")
        docs[rel] = json.loads(data)
    trellis = docs[TRELLIS_HEADERS]["files"]
    return build({f: v["tensors"] for f, v in docs[BASE_HEADERS]["files"].items()},
                 {k: v for k, v in trellis.items() if k.startswith(f"trellismx_v2/tp{C.TP}/")},
                 base_index=docs[BASE_INDEX]["weight_map"], trainable=docs[TRAINABLE_INDEX]["tensors"],
                 draft=trellis[DRAFT_FILE]["tensors"])


def _trainable_pairs(trainable: Mapping[str, Mapping], rank_headers: Mapping[str, Mapping]) -> tuple[tuple[str, str], ...]:
    """The trainable inventory must be exactly the expected one, and every weight must have an
    exported counterpart with the same element count (shape for params)."""
    want = expected_trainable_inventory()
    got = {k: (_TORCH_DTYPE.get(v["dtype"], v["dtype"]), list(v["shape"])) for k, v in trainable.items()}
    if set(got) != set(want):
        raise ProvenanceError(f"trainable inventory: missing {sorted(set(want) - set(got))[:3]}, "
                              f"unexpected {sorted(set(got) - set(want))[:3]}")
    bad = [k for k in want if got[k] != want[k]]
    if bad:
        raise ProvenanceError(f"trainable dtype/shape differ for {bad[:3]}: {[got[k] for k in bad[:3]]}")
    pairs: list[tuple[str, str]] = []
    for name, (_, shape) in sorted(want.items()):
        m = re.match(r"trainable_params\.layers\.(\d+)\.(.*)$", name)
        if m:
            layer, rest = int(m.group(1)), m.group(2)
            if rest.startswith("ffn.s0_"):
                continue  # EP8 rank-0 slices of the routed s0: superseded by the rank files
            rest = rest.replace("ffn.se_w", "ffn.shared_experts.w")
            key = (f"qad.dense.{rest.removesuffix('.weight_master')}.weight_fp8" if rest.endswith(".weight_master")
                   else f"qad.param.{rest}")
        elif (m := re.match(r"router_biases\.(\d+)$", name)):
            layer, key = int(m.group(1)), "qad.param.ffn.gate.bias"
        else:
            continue  # mxfp8_prev_exp: exponent hysteresis state for re-quantizing masters; not a weight
        t0 = rank_headers[_rank_path(layer, 0)]["tensors"]
        if key not in t0:
            raise ProvenanceError(f"trainable {name} has no exported counterpart {key}")
        exported = list(t0[key]["shape"])
        same = (math.prod(exported) == math.prod(shape)) if key.startswith("qad.dense.") else exported == shape
        if not same:
            raise ProvenanceError(f"trainable {name} shape {shape} does not match exported {key} {exported}")
        pairs.append((name, f"{_rank_path(layer, 0)}::{key}"))
    return tuple(pairs)


def check_complete(pmap: ProvenanceMap, required_prefixes: Iterable[str] = ("embed.", "head.", "norm.", "mtp.0.")) -> None:
    targets = pmap.by_target()
    for p in required_prefixes:
        if not any(t.startswith(p) for t in targets):
            raise ProvenanceError(f"no served tensor under {p!r}")
