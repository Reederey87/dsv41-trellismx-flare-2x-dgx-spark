"""W1-10 loader and export gate, W1-5 contract checks, W1-7 converter and header fetcher."""

from __future__ import annotations

import io
import json
import struct
import sys
from pathlib import Path

import pytest
import torch
from hyperflare_recipes.recipes.deepseek41.npk2 import contract as C
from hyperflare_recipes.recipes.deepseek41.npk2 import loader as L
from hyperflare_recipes.recipes.deepseek41.npk2 import schema as S
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import hf_headers
import pt_convert

# ---------- real lock and manifest ----------

def test_real_lock_and_manifest(hf_main):
    assert C.validate_lock(json.loads((hf_main / "npk2_lock.json").read_text())) == C.LOCK_SHA256
    files = C.validate_manifest(json.loads((hf_main / "trellismx_v2_manifest.json").read_text()))
    assert len(files) == 80 and files[1].rank == 1


def test_manifest_tamper_rejected(hf_main):
    m = json.loads((hf_main / "trellismx_v2_manifest.json").read_text())
    m["layers"][3]["ranks"][0]["bytes"] += 1
    with pytest.raises(C.ContractError, match="digest"):
        C.validate_manifest(m)


def test_lock_tamper_rejected(hf_main):
    lock = json.loads((hf_main / "npk2_lock.json").read_text())
    lock["tile_bytes"]["r25"] = 81
    with pytest.raises(C.ContractError):
        C.validate_lock(lock)


# ---------- synthetic end-to-end snapshot (2 layers, tiny geometry) ----------

LOCK_FIXTURE = Path(__file__).parent / "fixtures" / "npk2_lock.json"  # the pinned author lock (MIT, 4.7 KB)


def test_lock_fixture_is_the_pinned_lock():
    lock = json.loads((Path(__file__).resolve().parents[1] / "recipes" / "inputs.lock.json").read_text())
    assert L._sha256(LOCK_FIXTURE) == lock["canonical_digests"]["npk2_lock.json"]["raw"]
    assert C.validate_lock(json.loads(LOCK_FIXTURE.read_text())) == C.LOCK_SHA256

@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(C, "NUM_LAYERS", 2)
    monkeypatch.setattr(C, "NUM_EXPERTS", 6)
    monkeypatch.setattr(C, "HIDDEN", 8)
    monkeypatch.setattr(C, "INTERMEDIATE_PER_RANK", 4)
    monkeypatch.setattr(C, "SIDECAR_RANK", 4)
    monkeypatch.setattr(C, "matrix_tiles", lambda m, tp=2: 2)
    monkeypatch.setattr(C, "s0_width", lambda m, tp=2: 4 if m != "down" else 8)
    monkeypatch.setattr(S, "DENSE_ROWS_COLS", {"attn.wkv": (32, 64)})
    monkeypatch.setattr(S, "QAD_PARAMS_ALWAYS", {"attn_norm.weight": ("F32", [8])})
    monkeypatch.setattr(S, "QAD_PARAMS_OPTIONAL", {"final_norm.weight": ("F32", [8])})
    monkeypatch.setattr(S, "QAD_PARAM_LAYERS", {"final_norm.weight": (1,)})
    monkeypatch.setattr(S, "_expected_metadata",
                        lambda layer, rank: {k: v for k, v in _meta(layer, rank).items() if k != "gains_info_json"})


def _meta(layer, rank):
    return {"schema": C.SCHEMA, "codec": C.CODEC, "layer": str(layer), "rank": str(rank),
            "gains_info_json": json.dumps(C.GAINS)}


def _rank_file(path: Path, layer: int, rank: int, *, last: bool, bad_override: bool = False):
    rates = torch.tensor([[e % 5] * 3 for e in range(6)], dtype=torch.uint8)
    t = {"expert_rates_u8": rates, "gate_up_suh_fp16": torch.ones(8).half(), "down_svh_fp16": -torch.ones(8).half(),
         "down_in_signs_fp16": torch.ones(6, 4).half(), "moe_sidecar.u_bf16": torch.zeros(8, 2).bfloat16(),
         "moe_sidecar.v_bf16": torch.zeros(8, 2).bfloat16(), "dense.attn.wkv.s0_dense_fp16": torch.ones(32).half()}
    for mi, m in enumerate(C.MATRICES):
        for r in C.RATES:
            ids = torch.nonzero(rates[:, mi] == C.RATE_CODE[r]).flatten().to(torch.int32)
            if ids.numel():
                t[f"{r}.{m}.expert_ids"] = ids
                t[f"{r}.{m}.trellis"] = torch.full((ids.numel(), 2, C.TILE_BYTES[r]), layer * 10 + rank, dtype=torch.uint8)
                t[f"{r}.{m}.s0_fp16"] = torch.ones(ids.numel(), 4 if m != "down" else 8).half()
    if rank == 0:
        t["qad.dense.attn.wkv.weight_fp8"] = torch.zeros(32, 64).to(torch.float8_e4m3fn)
        t["qad.dense.attn.wkv.scale_e8m0"] = torch.full((32, 2), 0xFF if bad_override else 127, dtype=torch.uint8)
        t["qad.param.attn_norm.weight"] = torch.ones(8)
        if last:
            t["qad.param.final_norm.weight"] = torch.ones(8)
    save_file(t, str(path), metadata=_meta(layer, rank))


def _snapshot(root: Path, lock_src: Path, monkeypatch, *, bad_override_layer: int | None = None) -> Path:
    d = root / "trellismx_v2" / "tp2"
    d.mkdir(parents=True)
    layers = []
    for layer in range(2):
        ranks = []
        for rank in range(2):
            p = d / f"layer-{layer:03d}-rank-{rank}.safetensors"
            _rank_file(p, layer, rank, last=layer == 1, bad_override=layer == bad_override_layer)
            ranks.append({"rank": rank, "path": f"trellismx_v2/tp2/{p.name}", "bytes": p.stat().st_size,
                          "sha256": L._sha256(p)})
        layers.append({"layer": layer, "ranks": ranks})
    m = {"schema": C.SCHEMA, "codec": C.CODEC, "variant": C.VARIANT, "bit_mode": C.BIT_MODE,
         "layout_version": C.LAYOUT, "lock_sha256": C.LOCK_SHA256, "n_layers": 2, "n_experts": 6,
         "hidden_size": C.HIDDEN, "moe_intermediate_size": C.INTERMEDIATE, "layers": layers}
    digest = C.canonical_sha256(m, drop="manifest_sha256")
    monkeypatch.setattr(C, "STUDENT_MANIFEST_SHA256", digest)
    m["manifest_sha256"] = digest
    (root / "trellismx_v2_manifest.json").write_text(json.dumps(m))
    (root / "npk2_lock.json").write_bytes(lock_src.read_bytes())
    return root


def test_loader_end_to_end(tiny, tmp_path, monkeypatch):
    root = _snapshot(tmp_path / "snap", LOCK_FIXTURE, monkeypatch)
    assert L.detect_npk2_snapshot(root)
    src = L.resolve_npk2_source(root)
    assert len(src.files) == 4 and set(src.schemas) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert src.verified_ranks == {0, 1}
    dec, extra = L.load_layer_rank(src, 1, 0)
    assert dec.streams[0].numel() == sum(2 * C.TILE_BYTES[C.RATES[e % 5]] for e in range(6))
    assert (dec.streams[0] == 10).all()
    assert "qad.param.final_norm.weight" in extra["overrides"]
    dec1, extra1 = L.load_layer_rank(src, 1, 1)  # rank 1 gets its own codes and rank 0's overrides
    assert (dec1.streams[0] == 11).all() and set(extra1["overrides"]) == set(extra["overrides"])
    assert L.s0_dense_bytes(src, 1) == 2 * 32 * 2
    with safe_open(str(src.path(0, 0)), framework="pt", device="cpu") as a, \
            safe_open(str(src.path(0, 1)), framework="pt", device="cpu") as b:
        with pytest.raises(S.SchemaError, match="differs between rank 0 and rank 1"):
            S.check_rank_replicas(0, a.get_tensor, lambda k: -b.get_tensor(k) if k == "gate_up_suh_fp16"
                                  else b.get_tensor(k))
        S.check_rank_replicas(0, a.get_tensor, b.get_tensor)


def test_rank1_load_validates_rank0_overrides(tiny, tmp_path, monkeypatch):
    """The manifest hashes match, but a rank-0 override holds a NaN scale: rank 1 must refuse it too."""
    root = _snapshot(tmp_path / "snap", LOCK_FIXTURE, monkeypatch, bad_override_layer=0)
    src = L.resolve_npk2_source(root)
    for rank in (0, 1):
        with pytest.raises(S.SchemaError, match="0xFF"):
            L.load_layer_rank(src, 0, rank)
    L.load_layer_rank(src, 1, 1)  # the other layer is fine


def test_loader_detects_corruption(tiny, tmp_path, monkeypatch):
    root = _snapshot(tmp_path / "snap", LOCK_FIXTURE, monkeypatch)
    p = root / "trellismx_v2/tp2/layer-000-rank-1.safetensors"
    data = bytearray(p.read_bytes())
    data[-1] ^= 0xFF
    p.write_bytes(bytes(data))
    with pytest.raises(C.ContractError, match="sha256"):
        L.resolve_npk2_source(root)
    # A host may skip hashing rank 1, but then it can never load rank 1.
    src = L.resolve_npk2_source(root, hash_ranks=[0])
    L.load_layer_rank(src, 0, 0)
    with pytest.raises(C.ContractError, match="not hash-verified"):
        L.load_layer_rank(src, 0, 1)


def test_loader_refuses_unverified_sources(tiny, tmp_path, monkeypatch):
    root = _snapshot(tmp_path / "snap", LOCK_FIXTURE, monkeypatch)
    for bad in ([], [2], [0, 5]):
        with pytest.raises(C.ContractError, match="hash_ranks"):
            L.resolve_npk2_source(root, hash_ranks=bad)
    meta_only = L.resolve_npk2_source(root, verify_hashes=False)
    with pytest.raises(C.ContractError, match="not hash-verified"):
        L.load_layer_rank(meta_only, 0, 0)
    rank1_only = L.resolve_npk2_source(root, hash_ranks=[1])  # overrides need a verified rank 0
    with pytest.raises(C.ContractError, match="rank 0"):
        L.load_layer_rank(rank1_only, 0, 1)


def test_detect_is_false_for_plain_snapshot(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "manifest.json").write_text('{"codec": "p8"}')
    assert not L.detect_npk2_snapshot(tmp_path)


@pytest.mark.parametrize("marker", ["trellismx_v2_manifest.json", "npk2_lock.json", "trellismx_v2"])
def test_detect_partial_hf_snapshot(tmp_path, marker):
    (tmp_path / marker).mkdir() if marker == "trellismx_v2" else (tmp_path / marker).write_text("{}")
    assert L.detect_npk2_snapshot(tmp_path)


def test_detect_export_root_manifest(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"codec": C.CODEC}))
    assert L.detect_npk2_snapshot(tmp_path)


def test_detect_export_root_rank_file(tiny, tmp_path):
    d = tmp_path / "trellismx_tp2"
    d.mkdir()
    _rank_file(d / "layer-001-rank-1.safetensors", 1, 1, last=True)  # no layer 0, no manifest, no lock
    assert L.detect_npk2_snapshot(tmp_path)


def test_detect_checks_every_rank_file(tiny, tmp_path):
    """A plain rank file sorting first must not hide an NPK2 rank file after it."""
    d = tmp_path / "trellismx_tp2"
    d.mkdir()
    save_file({"x": torch.ones(1)}, str(d / "layer-000-rank-0.safetensors"), metadata={"codec": "p8"})
    assert not L.detect_npk2_snapshot(tmp_path)
    _rank_file(d / "layer-001-rank-1.safetensors", 1, 1, last=True)
    assert L.detect_npk2_snapshot(tmp_path)


@pytest.mark.parametrize("text", ["{not json", "[1, 2]"])
def test_detect_refuses_damaged_manifest(tmp_path, text):
    (tmp_path / "manifest.json").write_text(text)
    with pytest.raises(C.ContractError, match="manifest"):
        L.detect_npk2_snapshot(tmp_path)


def _gate(**kw):
    base = {"tensor_parallel": 2, "decode_context_parallel": 1, "hosts": 2, "sm": (12, 1), "draft_depth": 7,
            "mtp_only": True, "tiered_moe_offload": False, "s0_dense_bytes": 4_505_600}
    base.update(kw)
    return L.GateInputs(**base)


def test_export_gate_refuses_today():
    assert L.REQUIRED_KERNELS == ()
    with pytest.raises(L.ExportGateError, match="wave 2"):
        L.check_export_gate(_gate())  # no kernels registered yet: always refused, whatever the caller says
    assert "required_kernels" not in L.check_export_gate.__code__.co_varnames


def test_export_gate_resolves_kernels_itself(monkeypatch):
    monkeypatch.setattr(L, "REQUIRED_KERNELS", ("math:sqrt",))  # stands in for a wave 2 native symbol
    L.check_export_gate(_gate())
    for syms, match in [(("math:no_such_kernel",), "does not resolve"), (("no_such_module_x:f",), "does not resolve"),
                        (("fi_npk2_custom_op:decode",), "fallback"), (("math:pi",), "not callable")]:
        monkeypatch.setattr(L, "REQUIRED_KERNELS", syms)
        with pytest.raises(L.ExportGateError, match=match):
            L.check_export_gate(_gate())


def test_export_gate_config():
    for kw, match in [({"tensor_parallel": 4}, "tensor parallel"), ({"decode_context_parallel": 2}, "DCP"),
                      ({"sm": (12, 0)}, "GB10"), ({"sm": None}, "GB10"), ({"hosts": 1}, "hosts"),
                      ({"mtp_d_bytes": 16 << 20}, "MTP-D"), ({"mtp_only": False}, "MTP-only"),
                      ({"tiered_moe_offload": True}, "offload"), ({"s0_dense_bytes": 6 << 20}, "s0_dense"),
                      ({"draft_depth": -1}, "draft depth"), ({"s0_dense_bytes": 0}, "s0_dense"),
                      ({"mtp_d_bytes": -1}, "MTP-D")]:
        problems = L._config_problems(_gate(**kw))
        assert len(problems) == 1 and match in problems[0], (kw, problems)
    assert L._config_problems(_gate()) == []


def test_s0_dense_budget_from_shapes():
    per_layer = sum(rows for rows, _ in S.DENSE_ROWS_COLS.values()) * 2
    assert per_layer * C.NUM_LAYERS == 4_505_600 < C.S0_DENSE_MAX_BYTES


# ---------- converter ----------

def test_converter_round_trip(tmp_path):
    src = tmp_path / "ck.pt"
    torch.save({"trainable_params": {"layers.0.w": torch.randn(4, 4).bfloat16(), "layers.0.s": torch.tensor(1.5)},
                "router_biases": {0: torch.zeros(3)}, "extra": {"stage": "x", "step": 3, "labels": ["a", "b"]},
                "optimizer_state": {"state": {0: {"exp_avg": torch.ones(2)}}}}, src)
    idx = pt_convert.convert(src, tmp_path / "out")
    assert idx["dropped"]["optimizer_state"]["tensors"] == 1
    assert set(idx["tensors"]) == {"trainable_params.layers.0.w", "trainable_params.layers.0.s", "router_biases.0"}
    assert idx["structure"] == {"extra.stage": "x", "extra.step": 3, "extra.labels": ["a", "b"]}
    assert idx["pickle_audit"]["globals"]
    again = pt_convert.convert(src, tmp_path / "out2")
    assert {k: v["sha256"] for k, v in again["files"].items()} == {k: v["sha256"] for k, v in idx["files"].items()}


def test_converter_refuses_code_in_pickle(tmp_path):
    class Evil:
        def __reduce__(self):
            return (print, ("pwned",))

    src = tmp_path / "evil.pt"
    torch.save({"x": Evil()}, src)
    with pytest.raises(pt_convert.UnsafePickle, match="allowlist"):
        pt_convert.convert(src, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_converter_refuses_hidden_pickle_member(tmp_path):
    import zipfile
    src = tmp_path / "ck.pt"
    torch.save({"a": torch.ones(1)}, src)
    with zipfile.ZipFile(src, "a") as zf:
        zf.writestr("ck/config.p", b"\x80\x02cbuiltins\nexec\n.")
    with pytest.raises(pt_convert.UnsafePickle, match="unexpected archive members"):
        pt_convert.convert(src, tmp_path / "out")


def test_converter_publishes_only_complete_output(tmp_path, monkeypatch):
    src = tmp_path / "ck.pt"
    torch.save({"a": torch.ones(2)}, src)
    (tmp_path / "taken").mkdir()
    with pytest.raises(FileExistsError):
        pt_convert.convert(src, tmp_path / "taken")
    real, calls = pt_convert.file_sha256, []

    def drifting(p):  # the source "changes" after the first hash
        calls.append(p)
        return real(p) if len(calls) == 1 or Path(p) != src else "0" * 64

    monkeypatch.setattr(pt_convert, "file_sha256", drifting)
    with pytest.raises(ValueError, match="changed during"):
        pt_convert.convert(src, tmp_path / "out")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ck.pt", "taken"]  # no output, no staging left


def _pt_with(tmp_path, pickle_bytes):
    """A torch archive whose data.pkl is replaced by ``pickle_bytes`` (same member layout)."""
    import zipfile
    good = tmp_path / "good.pt"
    torch.save({"a": torch.ones(1)}, good)
    src = tmp_path / "ck.pt"
    with zipfile.ZipFile(good) as zin, zipfile.ZipFile(src, "w", zipfile.ZIP_STORED) as zout:
        for i in zin.infolist():
            zout.writestr(i.filename.replace("good/", "ck/"),
                          pickle_bytes if i.filename.endswith("/data.pkl") else zin.read(i))
    return src


@pytest.mark.parametrize(("pkl", "match"), [
    (b"\x80\x02(ibuiltins\nexec\n.", "INST"),            # protocol 0 INST import
    (b"\x80\x02\x82\x01.", "EXT1"),                         # extension registry import
    (b"\x80\x02}.\x80\x02cbuiltins\nexec\n.", "trailing"),  # second pickle after STOP
])
def test_converter_refuses_unsafe_opcodes(tmp_path, pkl, match):
    with pytest.raises(pt_convert.UnsafePickle, match=match):
        pt_convert.audit_archive(_pt_with(tmp_path, pkl))


def test_converter_refuses_concatenated_and_duplicate_archives(tmp_path):
    import zipfile
    src = tmp_path / "ck.pt"
    torch.save({"a": torch.ones(1)}, src)
    cat = tmp_path / "cat.pt"
    cat.write_bytes(src.read_bytes() + src.read_bytes())
    with pytest.raises(pt_convert.UnsafePickle):
        pt_convert.audit_archive(cat)
    dup = tmp_path / "dup.pt"
    dup.write_bytes(src.read_bytes())
    with pytest.warns(UserWarning), zipfile.ZipFile(dup, "a") as zf:
        zf.writestr("ck/byteorder", b"little")
    with pytest.raises(pt_convert.UnsafePickle, match="duplicate"):
        pt_convert.audit_archive(dup)


def test_converter_cli_requires_digest_and_isolation(tmp_path):
    src = tmp_path / "ck.pt"
    torch.save({"a": torch.ones(1)}, src)
    with pytest.raises(SystemExit):
        pt_convert.main([str(src), str(tmp_path / "o")])
    with pytest.raises(SystemExit):  # pytest does not run with python -I
        pt_convert.main([str(src), str(tmp_path / "o"), "--expected-sha256", pt_convert.file_sha256(src)])


def test_converter_refuses_old_torch():
    with pytest.raises(pt_convert.UnsafePickle, match="2.10"):
        pt_convert.check_torch_version("2.9.1+cu128")
    pt_convert.check_torch_version("2.16.0")


def test_converter_checks_expected_digest(tmp_path):
    src = tmp_path / "ck.pt"
    torch.save({"a": torch.ones(1)}, src)
    with pytest.raises(ValueError, match="sha256"):
        pt_convert.convert(src, tmp_path / "out", expected_sha256="0" * 64)


# ---------- header fetcher ----------

class _Resp:
    def __init__(self, status, body, headers):
        self.status, self._b, self.headers = status, io.BytesIO(body), headers

    def read(self, n=-1):
        return self._b.read(n)

    def getcode(self):
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _fake_file(header=None, data=b"\x00" * 4):
    hdr = header or json.dumps({"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}, "__metadata__": {"k": "v"}})
    hdr = hdr.encode()
    return struct.pack("<Q", len(hdr)) + hdr + data


def _opener(blob, *, status=206, lie=False, total=None, short=False, encoding=None):
    def op(req, timeout=60):
        a, b = map(int, req.headers["Range"].split("=")[1].split("-"))
        body = blob[a:b + 1] + (b"x" if lie else b"")
        headers = {"Content-Range": f"bytes {a}-{b}/{total or len(blob)}", "Content-Length": str(len(body))}
        if short:
            headers["Content-Length"], body = str(b - a + 1), body[:-1]
        if encoding:
            headers["Content-Encoding"] = encoding
        return _Resp(status, body, headers)
    return op


def test_header_fetch_ok():
    blob = _fake_file()
    h = hf_headers.read_remote_header("https://x/f", len(blob), opener=_opener(blob))
    assert h["metadata"] == {"k": "v"} and h["tensors"]["a"]["shape"] == [4]


@pytest.mark.parametrize("kw", [{"status": 200}, {"lie": True}, {"total": 999}, {"short": True},
                                {"encoding": "gzip"}])
def test_header_fetch_fails_closed(kw):
    blob = _fake_file()
    with pytest.raises(hf_headers.RangeRefused):
        hf_headers.read_remote_header("https://x/f", len(blob), opener=_opener(blob, **kw))


@pytest.mark.parametrize(("header", "data", "match"), [
    (('{"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}, "a": {"dtype": "U8", "shape": [4], '
     '"data_offsets": [0, 4]}}'), b"\x00" * 4, "duplicate"),
    ('{"a": {"dtype": "F16", "shape": [4], "data_offsets": [0, 4]}}', b"\x00" * 4, "shape x dtype"),
    (('{"a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}, "b": {"dtype": "U8", "shape": [2], '
     '"data_offsets": [3, 5]}}'), b"\x00" * 5, "gap or overlap"),
    ('{"a": {"dtype": "X9", "shape": [4], "data_offsets": [0, 4]}}', b"\x00" * 4, "dtype"),
])
def test_header_structure_rejected(header, data, match):
    blob = _fake_file(header, data)
    with pytest.raises(ValueError, match=match):
        hf_headers.read_remote_header("https://x/f", len(blob), opener=_opener(blob))


def test_header_metadata_must_be_an_object():
    blob = _fake_file('{"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}, "__metadata__": []}')
    with pytest.raises(ValueError, match="__metadata__"):
        hf_headers.read_remote_header("https://x/f", len(blob), opener=_opener(blob))


def _redirecting(blob, hops, location="https://cdn/f"):
    """An opener that answers ``hops`` times with a 302 (whose body must never be read), then serves."""
    import urllib.error
    import urllib.parse
    good, seen = _opener(blob), []

    class Body(io.BytesIO):
        def read(self, *a):
            raise AssertionError("redirect body was read")

    def op(req, timeout=60):
        if not req.has_header("Host"):  # what urllib's HTTP handler does to the request in place
            req.add_unredirected_header("Host", urllib.parse.urlsplit(req.full_url).netloc)
        seen.append((req.full_url, req.get_header("Host"), req.get_header("Range")))
        if len(seen) <= hops:
            raise urllib.error.HTTPError(req.full_url, 302, "Found", {"Location": location}, Body())
        return good(req, timeout)
    return op, seen


def test_header_fetch_follows_bounded_redirects():
    blob = _fake_file()
    op, seen = _redirecting(blob, 1)
    hf_headers.fetch_range("https://x/f", 0, 8, len(blob), opener=op)
    assert seen == [("https://x/f", "x", "bytes=0-7"), ("https://cdn/f", "cdn", "bytes=0-7")]  # no stale Host
    with pytest.raises(hf_headers.RangeRefused, match="more than"):
        hf_headers.fetch_range("https://x/f", 0, 8, len(blob), opener=_redirecting(blob, 99)[0])
    with pytest.raises(hf_headers.RangeRefused, match="non-HTTPS"):
        hf_headers.fetch_range("https://x/f", 0, 8, len(blob), opener=_redirecting(blob, 1, "http://cdn/f")[0])


def test_header_length_cap():
    blob = _fake_file()
    with pytest.raises(hf_headers.RangeRefused, match="header length"):
        hf_headers.read_remote_header("https://x/f", len(blob), max_header=8, opener=_opener(blob))


def test_header_cli_include_narrows(monkeypatch, tmp_path):
    class F:
        def __init__(self, path):
            self.path, self.size, self.lfs = path, 1, None

    class Api:
        def list_repo_tree(self, *a, **k):
            return [F("a/x.safetensors"), F("b/y.safetensors")]

    seen = []
    monkeypatch.setattr(hf_headers, "HfApi", Api)
    monkeypatch.setattr(hf_headers, "read_remote_header", lambda url, size, **k: seen.append(url) or {"header_len": 1,
                                                                                                    "tensors": {}})
    hf_headers.main(["r/m", "a" * 40, str(tmp_path / "o.json"), "--include", "a/*"])
    assert seen == ["https://huggingface.co/r/m/resolve/" + "a" * 40 + "/a/x.safetensors"]
    with pytest.raises(SystemExit):
        hf_headers.main(["r/m", "a" * 40, str(tmp_path / "o.json"), "--include", "zzz/*"])


def test_header_size_mismatch_rejected():
    blob = _fake_file()
    with pytest.raises(ValueError, match="covers"):
        hf_headers.read_remote_header("https://x/f", len(blob) + 1, opener=_opener(blob + b"\x00"))
