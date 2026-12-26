"""Convert an untrusted PyTorch ``.pt`` pickle into vetted safetensors (wave 1, W1-7).

Trust boundary:
0. The source must match the expected SHA-256 (required on the command line), and torch must be
   2.10 or newer (older versions have known ``weights_only=True`` bypasses).
1. Before anything is unpickled, the archive is checked: a plain zip starting at byte 0 (no
   prefixed or concatenated archive), unique member names, one root folder, only the members a
   ``torch.save`` checkpoint writes, exactly one ``data.pkl`` under a size cap. The ``data.pkl``
   bytes that torch's own archive reader returns must equal the ones Python's ``zipfile`` returns,
   so the stream audited is the stream loaded. That stream is disassembled with ``pickletools``
   (which never executes it): every opcode must be on a plain-data allowlist (no ``INST``,
   ``OBJ``, ``NEWOBJ``, ``BUILD``, ``EXT*``, text ``PERSID``), the stream must end at its single
   ``STOP``, and every imported global must be on ``ALLOWED_GLOBALS`` (``OrderedDict``, the tensor
   and parameter rebuild helpers, typed storages and dtypes). Anything else aborts the run.
2. The file is then loaded with ``torch.load(weights_only=True, mmap=True)``: PyTorch's
   restricted unpickler, without reading the whole file into memory. The source is hashed again
   after the round trip, so a file changed during the run is caught.
3. Tensors are flattened to dotted names (``trainable_params.layers.0.attn.wq_a.weight``) and
   written as safetensors shards. Every non-tensor leaf (strings, numbers, lists, labels, masks
   given as Python lists) is kept in a JSON ``structure`` record so nothing is silently lost.
4. Each written shard is re-opened and every tensor compared bit-for-bit with the source.
5. Everything is written to a staging folder next to OUT_DIR and published with one rename after
   all checks pass. OUT_DIR must not exist; a failed run never publishes, and a staging folder it
   cannot delete is named in the error.

Run it isolated: ``env -i HOME=$TMPDIR /abs/path/to/uv run --project KIT python -I
KIT/tools/pt_convert.py SRC.pt OUT_DIR --expected-sha256 HEX`` from an empty working directory,
away from signing keys, token files and runtime trees. The command line refuses to run without
``python -I``. This is process hygiene, not an OS sandbox: the converter still has the user's file
and network access, which is why the pickle is audited before it is loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pickletools
import re
import shutil
import sys
import tempfile
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

CONVERTER_VERSION = "pt-convert.v1"
DEFAULT_SHARD_BYTES = 4 << 30
DEFAULT_DROP = ("optimizer_state",)
MAX_PICKLE_BYTES = 64 << 20  # the real data.pkl is 96,505 bytes

# Opcodes a plain torch.save checkpoint (dicts, lists, tuples, numbers, strings, tensors) emits.
# Object construction and extension-registry imports (INST, OBJ, NEWOBJ*, BUILD, EXT1/2/4) and the
# text PERSID are refused, so GLOBAL/STACK_GLOBAL are the only ways to name a callable.
ALLOWED_OPCODES = frozenset({
    "PROTO", "FRAME", "STOP", "MARK", "EMPTY_DICT", "EMPTY_LIST", "EMPTY_TUPLE", "TUPLE", "TUPLE1",
    "TUPLE2", "TUPLE3", "APPEND", "APPENDS", "SETITEM", "SETITEMS", "BINPUT", "LONG_BINPUT", "MEMOIZE",
    "BINGET", "LONG_BINGET", "BININT", "BININT1", "BININT2", "LONG1", "BINFLOAT", "NONE", "NEWTRUE",
    "NEWFALSE", "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "SHORT_BINBYTES", "BINBYTES",
    "BINBYTES8", "GLOBAL", "STACK_GLOBAL", "REDUCE", "BINPERSID",
})

# Globals a plain tensor checkpoint needs. Anything else (a class, a function, os.system) fails.
ALLOWED_GLOBALS = frozenset({
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch._utils", "_rebuild_parameter_with_state"),
    ("torch", "BFloat16Storage"), ("torch", "HalfStorage"), ("torch", "FloatStorage"),
    ("torch", "DoubleStorage"), ("torch", "ByteStorage"), ("torch", "CharStorage"),
    ("torch", "ShortStorage"), ("torch", "IntStorage"), ("torch", "LongStorage"),
    ("torch", "BoolStorage"), ("torch", "UntypedStorage"),
    ("torch", "float8_e4m3fn"), ("torch", "float8_e5m2"), ("torch", "float8_e8m0fnu"),
    ("torch", "bfloat16"), ("torch", "float16"), ("torch", "float32"), ("torch", "float64"),
    ("torch", "uint8"), ("torch", "int8"), ("torch", "int16"), ("torch", "int32"),
    ("torch", "int64"), ("torch", "bool"), ("torch", "uint16"), ("torch", "uint32"),
})


class UnsafePickle(RuntimeError):
    """The archive or its pickle is outside the allowlists; it was not loaded."""


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def pickle_globals(data: bytes) -> set[tuple[str, str]]:
    """Return every (module, name) a pickle stream imports, without executing it.

    Every opcode must be in ``ALLOWED_OPCODES`` and the stream must end exactly at its ``STOP``.
    ``STACK_GLOBAL`` is accepted only when the two ops right before it push literal strings; a
    memo fetch or any computed operand fails closed.
    """
    found: set[tuple[str, str]] = set()
    recent: list[tuple[str, object]] = []
    string_ops = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8"}
    stop_at = None
    for op, arg, pos in pickletools.genops(io.BytesIO(data)):
        if op.name not in ALLOWED_OPCODES:
            raise UnsafePickle(f"pickle opcode {op.name} at byte {pos} is outside the allowlist")
        if op.name == "STOP":
            stop_at = pos
        if op.name == "GLOBAL":
            module, name = str(arg).split(" ", 1)
            found.add((module, name))
        elif op.name == "STACK_GLOBAL":
            ops = [o for o in recent if o[0] != "MEMOIZE"][-2:]
            if len(ops) != 2 or any(o[0] not in string_ops for o in ops):
                raise UnsafePickle("STACK_GLOBAL operands are not two literal strings")
            found.add((str(ops[0][1]), str(ops[1][1])))
        recent = (recent + [(op.name, arg)])[-4:]
    if stop_at != len(data) - 1:
        raise UnsafePickle(f"pickle stream does not end at its STOP ({stop_at} vs {len(data) - 1}): trailing data")
    return found


MIN_TORCH = (2, 10)  # CVE-2025-32434 (< 2.6) and CVE-2026-24747 (< 2.10) bypass weights_only=True
_MEMBER_RE = re.compile(r"[^/\n]+/(data\.pkl|data/\d+|version|byteorder|\.format_version|\.storage_alignment"
                        r"|\.data/version|\.data/serialization_id)")  # used with fullmatch


def check_torch_version(version: str = torch.__version__) -> None:
    major, minor = (int(x) for x in re.match(r"(\d+)\.(\d+)", version).groups())
    if (major, minor) < MIN_TORCH:
        raise UnsafePickle(f"torch {version} has known weights_only=True bypasses; need >= 2.10")


def audit_archive(path: Path) -> dict[str, Any]:
    """Accept only the members a plain ``torch.save`` writes, with one root folder, and check the
    single pickle stream against ``ALLOWED_GLOBALS``. A second pickle hidden under another name
    (a known scanner-evasion trick) is refused by the member allowlist."""
    if not zipfile.is_zipfile(path):
        raise UnsafePickle(f"{path} is not a torch zip archive (legacy pickle format refused)")
    with path.open("rb") as fh:
        if fh.read(4) != b"PK\x03\x04":
            raise UnsafePickle(f"{path}: the archive does not start at byte 0 (prefixed or concatenated zip)")
    with zipfile.ZipFile(path) as zf:
        infos = zf.infolist()
        names = [i.filename for i in infos]
        if len(set(names)) != len(names):
            raise UnsafePickle(f"{path}: duplicate archive member names")
        if min(i.header_offset for i in infos) != 0:
            raise UnsafePickle(f"{path}: first member is not at byte 0 (prefixed or concatenated zip)")
        roots = {n.split("/", 1)[0] for n in names}
        odd = [n for n in names if not _MEMBER_RE.fullmatch(n)]
        if len(roots) != 1 or odd:
            raise UnsafePickle(f"{path}: unexpected archive members {odd[:5]} or roots {sorted(roots)[:3]}")
        pkl = [i for i in infos if i.filename.endswith("/data.pkl")]
        if len(pkl) != 1:
            raise UnsafePickle(f"{path}: expected exactly one data.pkl, found {len(pkl)}")
        if pkl[0].file_size > MAX_PICKLE_BYTES:
            raise UnsafePickle(f"{path}: data.pkl is {pkl[0].file_size} B > {MAX_PICKLE_BYTES} B")
        data = zf.read(pkl[0])
    torch_data = bytes(torch._C.PyTorchFileReader(str(path)).get_record("data.pkl"))
    if torch_data != data:
        raise UnsafePickle(f"{path}: torch's archive reader sees a different data.pkl than zipfile")
    pkl_names = [pkl[0].filename]
    seen = pickle_globals(data)
    bad = sorted(seen - ALLOWED_GLOBALS)
    if bad:
        raise UnsafePickle(f"{path} imports globals outside the allowlist: {bad}")
    return {"pickle_streams": pkl_names, "members": len(names), "globals": sorted(f"{m}.{n}" for m, n in seen),
            "torch": torch.__version__}


def flatten(obj: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Yield (dotted_name, leaf) for nested dicts/lists/tuples; leaves are tensors or scalars.

    Parameter names that already contain dots stay as they are; collisions are caught by the
    caller's duplicate check.
    """
    if isinstance(obj, dict):
        if not obj and prefix:
            yield prefix[:-1], {}
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}{k}.")
    elif isinstance(obj, (list, tuple)) and any(isinstance(x, (torch.Tensor, dict, list, tuple)) for x in obj):
        for i, x in enumerate(obj):
            yield from flatten(x, f"{prefix}{i}.")
    else:
        yield prefix[:-1], obj


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit-exact tensor equality (NaN-safe, works for float8 and 0-dim tensors)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.numel() == 0:
        return True
    return torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))


def _json_leaf(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_json_leaf(x) for x in v]
    if isinstance(v, torch.dtype):
        return str(v)
    if isinstance(v, dict) and not v:
        return {}
    raise TypeError(f"unsupported non-tensor leaf type {type(v).__name__}")


def convert(src: Path, out_dir: Path, *, drop: tuple[str, ...] = DEFAULT_DROP,
            shard_bytes: int = DEFAULT_SHARD_BYTES, expected_sha256: str | None = None) -> dict[str, Any]:
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; the converter only publishes into a new folder")
    src_sha = file_sha256(src)
    if expected_sha256 is not None and src_sha != expected_sha256:
        raise ValueError(f"{src}: sha256 {src_sha} != expected {expected_sha256}")
    check_torch_version()
    audit = audit_archive(src)
    payload = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(payload, dict):
        payload = {"value": payload}

    dropped: dict[str, dict[str, Any]] = {}
    tensors: dict[str, torch.Tensor] = {}
    structure: dict[str, Any] = {}
    for top in list(payload):
        if top in drop:
            leaves = list(flatten(payload[top], f"{top}."))
            dropped[top] = {
                "tensors": sum(isinstance(v, torch.Tensor) for _, v in leaves),
                "bytes": sum(v.numel() * v.element_size() for _, v in leaves if isinstance(v, torch.Tensor)),
            }
            continue
        for name, leaf in flatten(payload[top], f"{top}."):
            if name in tensors or name in structure:
                raise ValueError(f"duplicate flattened name {name!r}")
            if isinstance(leaf, torch.Tensor):
                tensors[name] = leaf
            else:
                structure[name] = _json_leaf(leaf)

    shards: list[list[str]] = [[]]
    size = 0
    for name in sorted(tensors):
        nb = tensors[name].numel() * tensors[name].element_size()
        if shards[-1] and size + nb > shard_bytes:
            shards.append([])
            size = 0
        shards[-1].append(name)
        size += nb

    # One key only: safetensors keeps metadata in an unordered map, so several keys make the header
    # (and the file digest) differ from run to run. A single sorted JSON value keeps the output reproducible.
    meta = {"pt_convert": json.dumps({"converter": CONVERTER_VERSION, "source_name": src.name,
                                      "source_sha256": src_sha}, sort_keys=True)}
    # Everything is written and checked in a staging folder next to out_dir, then published with one
    # rename. A failure (including a source that changed under us) leaves no output behind.
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.staging-", dir=out_dir.parent))
    try:
        index = _write_shards(src, src_sha, stage, tensors, shards, meta, audit, dropped, structure)
        if out_dir.exists():
            raise FileExistsError(f"{out_dir} appeared during the conversion")
        stage.chmod(0o755)  # mkdtemp makes it 0700
        stage.rename(out_dir)
    except BaseException as e:
        try:
            shutil.rmtree(stage)
        except OSError as err:
            e.add_note(f"staging folder {stage} was not removed ({err}); delete it by hand")
        raise
    return index


def _write_shards(src: Path, src_sha: str, out_dir: Path, tensors: dict[str, torch.Tensor], shards: list[list[str]],
                  meta: dict[str, str], audit: dict, dropped: dict, structure: dict) -> dict[str, Any]:
    files: dict[str, Any] = {}
    for i, names in enumerate(shards):
        fname = f"{src.stem}-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        part = {n: tensors[n].detach().contiguous().clone() for n in names}
        tmp = out_dir / (fname + ".tmp")
        save_file(part, str(tmp), metadata=meta)
        tmp.replace(out_dir / fname)
        with safe_open(str(out_dir / fname), framework="pt", device="cpu") as fh:
            if set(fh.keys()) != set(names):
                raise AssertionError(f"{fname}: key set changed on write")
            for n in names:
                if not same_bits(fh.get_tensor(n), part[n]):
                    raise AssertionError(f"{fname}: tensor {n} differs after round trip")
        del part
        files[fname] = {"sha256": file_sha256(out_dir / fname), "bytes": (out_dir / fname).stat().st_size, "tensors": len(names)}

    if file_sha256(src) != src_sha:
        raise ValueError(f"{src} changed during the conversion")
    index = {
        "converter": CONVERTER_VERSION,
        "source": {"name": src.name, "sha256": src_sha, "bytes": src.stat().st_size},
        "pickle_audit": audit,
        "dropped": dropped,
        "structure": structure,
        "weight_map": {n: fn for fn, names in zip(files, shards) for n in names},
        "tensors": {n: {"dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape)} for n, t in sorted(tensors.items())},
        "files": files,
    }
    (out_dir / f"{src.stem}.index.json").write_text(json.dumps(index, indent=1, sort_keys=True))
    return index


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--expected-sha256", required=True, help="pinned SHA-256 of SRC (64 lowercase hex)")
    ap.add_argument("--keep", action="append", default=[], help="top-level key to keep even if dropped by default")
    ap.add_argument("--shard-bytes", type=int, default=DEFAULT_SHARD_BYTES)
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{64}", args.expected_sha256):
        ap.error("--expected-sha256 must be 64 lowercase hex characters")
    if not sys.flags.isolated:
        ap.error("run with python -I (isolated mode); see the module docstring")
    drop = tuple(k for k in DEFAULT_DROP if k not in args.keep)
    idx = convert(args.src, args.out_dir, drop=drop, shard_bytes=args.shard_bytes, expected_sha256=args.expected_sha256)
    print(json.dumps({"files": idx["files"], "dropped": idx["dropped"], "tensors": len(idx["tensors"]),
                      "structure_keys": len(idx["structure"]), "globals": idx["pickle_audit"]["globals"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
