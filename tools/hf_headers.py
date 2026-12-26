"""Read safetensors headers from Hugging Face without downloading the payload (wave 1, W1-7).

Each file costs two bounded HTTP range requests: the 8-byte length prefix, then the JSON header.
The fetch fails closed: a reply that is not a 206 partial response for exactly the requested
range of a file of the expected size (``Content-Range`` and ``Content-Length`` both checked,
no content encoding), or a header larger than ``--max-header-bytes``, aborts the run. The body is
read up to the requested length and never past it. The header is then checked strictly: unique
keys, known dtypes, integer shapes and offsets, each tensor's byte count equal to its shape times
its dtype size, and offsets that tile the data section exactly.

Redirects (Hugging Face sends LFS files to a CDN) are followed by this module, not by urllib: at
most ``MAX_REDIRECTS`` hops, HTTPS only, and a redirect reply is closed without reading its body.

This bounds what is requested; it does not prove the server sent genuine bytes. The lock pins the
fetched header JSON by SHA-256, and the rank files themselves are hashed on the head before use.

Usage:
    uv run python tools/hf_headers.py REPO REVISION OUT.json [--include GLOB ...]
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import math
import re
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi

MAX_HEADER_BYTES = 4 * 1024 * 1024  # real headers here are <= 262 KiB (base shards); 4 MiB bounds a false prefix
_CHUNK = 1 << 16
MAX_REDIRECTS = 5
_REDIRECTS = (301, 302, 303, 307, 308)
DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "I16": 2, "U16": 2,
               "F16": 2, "BF16": 2, "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8}


class RangeRefused(RuntimeError):
    """The server did not honour a bounded range request; nothing past the range was read."""


def _url(repo: str, revision: str, path: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{path}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # urllib then raises HTTPError for the 3xx; _open follows it explicitly


_OPEN = urllib.request.build_opener(_NoRedirect).open


def _open(req: urllib.request.Request, opener):
    """Open ``req``, following at most ``MAX_REDIRECTS`` HTTPS redirects without reading their bodies."""
    for _ in range(MAX_REDIRECTS + 1):
        try:
            return opener(req, timeout=60)
        except urllib.error.HTTPError as e:
            if e.code not in _REDIRECTS:
                raise
            location = e.headers.get("Location")
            e.close()
            if not location:
                raise RangeRefused(f"{req.full_url}: redirect {e.code} without Location") from None
            nxt = urllib.parse.urljoin(req.full_url, location)
            if urllib.parse.urlsplit(nxt).scheme != "https":
                raise RangeRefused(f"{req.full_url}: redirect to non-HTTPS {nxt}") from None
            # Only the headers we set (Range, Accept-Encoding, User-Agent). header_items() would also
            # carry the Host urllib added for the previous hop and send it to the CDN.
            req = urllib.request.Request(nxt, headers=dict(req.headers))
    raise RangeRefused(f"{req.full_url}: more than {MAX_REDIRECTS} redirects")


def fetch_range(url: str, start: int, length: int, file_size: int, *, opener=_OPEN) -> bytes:
    """Return exactly ``length`` bytes at ``start`` of a ``file_size``-byte file; refuse anything but
    a 206 reply for exactly that range. Never reads past ``length`` bytes of the body."""
    if length <= 0 or start < 0 or start + length > file_size:
        raise ValueError(f"range {start}+{length} is outside a {file_size}-byte file")
    end = start + length - 1
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
                                               "User-Agent": "hf-headers/1"})
    with _open(req, opener) as resp:
        status = getattr(resp, "status", None) or resp.getcode()
        if status != 206:
            raise RangeRefused(f"{url}: expected 206 for bytes={start}-{end}, got {status}")
        content_range = resp.headers.get("Content-Range", "")
        if content_range != f"bytes {start}-{end}/{file_size}":
            raise RangeRefused(f"{url}: Content-Range {content_range!r} != bytes {start}-{end}/{file_size}")
        if resp.headers.get("Content-Length") != str(length):
            raise RangeRefused(f"{url}: Content-Length {resp.headers.get('Content-Length')!r} != {length}")
        if resp.headers.get("Content-Encoding", "identity") != "identity":
            raise RangeRefused(f"{url}: encoded body refused")
        out = bytearray()
        while len(out) < length:
            chunk = resp.read(min(_CHUNK, length - len(out)))
            if not chunk:
                break
            out += chunk
        if len(out) != length:
            raise RangeRefused(f"{url}: body is {len(out)} bytes, expected {length}")
    return bytes(out)


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate key in safetensors header: {k!r}")
        out[k] = v
    return out


def _int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def parse_header(raw: bytes, file_size: int, source: str) -> dict:
    """Validate a safetensors header against the file size: unique keys, known dtypes, byte counts that
    match shape x dtype, offsets contiguous, sorted and complete."""
    header = json.loads(raw, object_pairs_hook=_unique_keys)
    meta = header.pop("__metadata__", {})
    if not isinstance(meta, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in meta.items()):
        raise ValueError(f"{source}: __metadata__ must map strings to strings")
    spans = []
    for k, v in header.items():
        if not isinstance(v, dict):
            raise ValueError(f"{source}: tensor {k} entry is not an object")  # noqa: TRY004 (one error type for a bad header)
        dtype, shape, offs = v.get("dtype"), v.get("shape"), v.get("data_offsets")
        if dtype not in DTYPE_BYTES or not isinstance(shape, list) or not all(_int(d) for d in shape):
            raise ValueError(f"{source}: tensor {k} has dtype {dtype!r} / shape {shape!r}")
        if not (isinstance(offs, list) and len(offs) == 2 and all(_int(o) for o in offs)):
            raise ValueError(f"{source}: tensor {k} has data_offsets {offs!r}")
        if offs[1] - offs[0] != math.prod(shape) * DTYPE_BYTES[dtype]:
            raise ValueError(f"{source}: tensor {k} spans {offs[1] - offs[0]} B, shape x dtype needs "
                             f"{math.prod(shape) * DTYPE_BYTES[dtype]} B")
        spans.append((offs[0], offs[1], k))
    cursor = 0
    for begin, end, name in sorted(spans):
        if begin != cursor:
            raise ValueError(f"{source}: tensor {name} offsets [{begin},{end}) leave a gap or overlap at {cursor}")
        cursor = end
    expected = 8 + len(raw) + cursor
    if expected != file_size:
        raise ValueError(f"{source}: header covers {expected} bytes, file has {file_size}")
    tensors = {k: {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": v["data_offsets"]} for k, v in header.items()}
    return {"metadata": meta, "tensors": tensors}


def read_remote_header(url: str, file_size: int, *, max_header: int = MAX_HEADER_BYTES, opener=_OPEN) -> dict:
    (n,) = struct.unpack("<Q", fetch_range(url, 0, 8, file_size, opener=opener))
    if n <= 0 or n > max_header or 8 + n > file_size:
        raise RangeRefused(f"{url}: header length {n} outside (0, {max_header}] or past file end")
    raw = fetch_range(url, 8, n, file_size, opener=opener)
    out = parse_header(raw, file_size, url)
    out["header_len"] = n
    out["header_sha256"] = hashlib.sha256(raw).hexdigest()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("repo")
    ap.add_argument("revision", help="full 40-char commit id (branch names are refused)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--include", action="append", default=None, help="glob; repeatable (default *.safetensors)")
    ap.add_argument("--max-header-bytes", type=int, default=MAX_HEADER_BYTES)
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        ap.error("revision must be a full lowercase commit id")
    includes = args.include or ["*.safetensors"]

    entries = [
        f for f in HfApi().list_repo_tree(args.repo, revision=args.revision, recursive=True, expand=True)
        if hasattr(f, "size") and any(fnmatch.fnmatch(f.path, g) for g in includes)
    ]
    if not entries:
        ap.error(f"no files match {includes}")
    result = {"repo": args.repo, "revision": args.revision, "files": {}}
    for i, f in enumerate(sorted(entries, key=lambda e: e.path)):
        hdr = read_remote_header(_url(args.repo, args.revision, f.path), f.size, max_header=args.max_header_bytes)
        hdr.update(size=f.size, lfs_sha256=f.lfs.sha256 if f.lfs else None)
        result["files"][f.path] = hdr
        print(f"[{i + 1}/{len(entries)}] {f.path} header={hdr['header_len']} tensors={len(hdr['tensors'])}", file=sys.stderr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
