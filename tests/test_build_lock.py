"""Direct tests for the input lock builder's cross-checks (no network)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build_lock


def test_git_blob_id_matches_git(tmp_path):
    p = tmp_path / "f.json"
    p.write_bytes(b'{"a": 1}\n')
    want = subprocess.run(["git", "hash-object", str(p)], capture_output=True, text=True, check=True).stdout.strip()
    assert build_lock.git_blob_id(p.read_bytes()) == want


def test_fill_small_refuses_a_stale_local_copy(tmp_path):
    (tmp_path / "config.json").write_bytes(b"BBBB")  # same size as the HF blob, different bytes
    files = {"config.json": {"size": 4, "sha256": None, "_blob": build_lock.git_blob_id(b"AAAA")}}
    with pytest.raises(SystemExit, match="not the HF blob"):
        build_lock.fill_small(files, tmp_path, "r/m", "a" * 40)
    (tmp_path / "config.json").write_bytes(b"AAAA")
    files["config.json"]["_blob"] = build_lock.git_blob_id(b"AAAA")
    build_lock.fill_small(files, tmp_path, "r/m", "a" * 40)
    assert files["config.json"]["sha256"] and "_blob" not in files["config.json"]


def test_check_headers_binds_revision_and_tree(tmp_path):
    files = {"x.safetensors": {"size": 10, "sha256": "ab" * 32}}
    p = tmp_path / "h.json"
    doc = {"repo": "r/m", "revision": "a" * 40, "files": {"x.safetensors": {"size": 10, "lfs_sha256": "ab" * 32}}}
    p.write_text(json.dumps(doc))
    assert len(build_lock.check_headers(p, "r/m", "a" * 40, files)) == 64
    with pytest.raises(SystemExit, match="not a header fetch"):
        build_lock.check_headers(p, "r/m", "b" * 40, files)
    doc["files"]["x.safetensors"]["size"] = 11
    p.write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="disagrees"):
        build_lock.check_headers(p, "r/m", "a" * 40, files)


def test_check_headers_requires_the_full_set(tmp_path):
    files = {"x.safetensors": {"size": 10, "sha256": "ab" * 32}, "y.safetensors": {"size": 5, "sha256": "cd" * 32},
             "README.md": {"size": 1, "sha256": "ef" * 32}}
    p = tmp_path / "h.json"
    p.write_text(json.dumps({"repo": "r/m", "revision": "a" * 40,
                             "files": {"x.safetensors": {"size": 10, "lfs_sha256": "ab" * 32}}}))
    with pytest.raises(SystemExit, match="header set differs"):
        build_lock.check_headers(p, "r/m", "a" * 40, files)


def _vetted(tmp_path):
    (tmp_path / "s-1.safetensors").write_bytes(b"0123")
    pt = {"size": 9, "sha256": "ab" * 32}
    idx = {"source": {"name": "student_trainable.pt", "sha256": pt["sha256"], "bytes": 9},
           "tensors": {"a": {}, "b": {}}, "weight_map": {"a": "s-1.safetensors", "b": "s-1.safetensors"},
           "files": {"s-1.safetensors": {"bytes": 4, "tensors": 2, "sha256": build_lock.sha256(tmp_path / "s-1.safetensors")}}}
    return idx, pt


@pytest.mark.parametrize(("edit", "match"), [
    (lambda i: i["weight_map"].pop("b"), "weight_map keys"),
    (lambda i: i["files"]["s-1.safetensors"].__setitem__("tensors", 3), "mapped tensors"),
    (lambda i: i["files"]["s-1.safetensors"].__setitem__("bytes", 5), "changed since"),
    (lambda i: i["source"].__setitem__("bytes", 8), "pinned student_trainable"),
    (lambda i: i["files"].clear(), "no output files"),
])
def test_check_vetted_is_two_way(tmp_path, edit, match):
    idx, pt = _vetted(tmp_path)
    build_lock.check_vetted(tmp_path, idx, pt)
    edit(idx)
    with pytest.raises(SystemExit, match=match):
        build_lock.check_vetted(tmp_path, idx, pt)


def test_git_head_requires_the_clone(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="missing"):
        build_lock.git_head("no-such-clone-xyz", "0" * 40)
