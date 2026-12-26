"""W1-9 schema adapter: header contract, payload validation, decoder streams."""

from __future__ import annotations

import copy
import json

import pytest
import torch
from hyperflare_recipes.recipes.deepseek41.npk2 import contract as C
from hyperflare_recipes.recipes.deepseek41.npk2 import schema as S

R0, R1 = "trellismx_v2/tp2/layer-001-rank-0.safetensors", "trellismx_v2/tp2/layer-001-rank-1.safetensors"


# ---------- real headers (all 80 files) ----------

def test_all_real_rank_headers_pass(trellis_headers):
    n = 0
    for path, h in trellis_headers.items():
        if "/tp2/" not in path:
            continue
        s = S.RankFileSchema.from_header(path, h["metadata"], h["tensors"])
        assert sum(g.count for g in s.groups_for("down")) == C.NUM_EXPERTS
        assert bool(s.qad_dense) == (s.rank == 0)
        n += 1
    assert n == C.NUM_LAYERS * C.TP


@pytest.mark.parametrize("mutate,match", [
    (lambda h: h["metadata"].__setitem__("bit_mode", "monokor"), "bit_mode"),
    (lambda h: h["metadata"].__setitem__("gain_absorbed_in_s0", "false"), "gain_absorbed"),
    (lambda h: h["metadata"].__setitem__("extra_key", "1"), "unexpected"),
    (lambda h: h["metadata"].__setitem__("gains_info_json", '{"r20":1}'), "gains_info_json"),
    (lambda h: h["tensors"].pop("r20.gate.s0_fp16"), "r20.gate.s0_fp16"),
    (lambda h: h["tensors"]["r25.up.trellis"].__setitem__("shape", [75, 23040, 64]), "r25.up.trellis"),
    (lambda h: h["tensors"].__setitem__("stray", {"dtype": "U8", "shape": [1]}), "unexpected tensors"),
    (lambda h: h["tensors"].pop("qad.param.ffn.gate.bias"), "missing trained"),
    (lambda h: h["tensors"]["r40.gate.expert_ids"].__setitem__("shape", [36]), "count"),
])
def test_header_mutations_rejected(trellis_headers, mutate, match):
    h = copy.deepcopy(trellis_headers[R0])
    mutate(h)
    with pytest.raises(S.SchemaError, match=match):
        S.RankFileSchema.from_header(R0, h["metadata"], h["tensors"])


def test_rank1_must_not_carry_overrides(trellis_headers):
    h = copy.deepcopy(trellis_headers[R1])
    h["tensors"]["qad.param.attn_norm.weight"] = {"dtype": "F32", "shape": [5120]}
    with pytest.raises(S.SchemaError, match="only rank 0"):
        S.RankFileSchema.from_header(R1, h["metadata"], h["tensors"])


def test_filename_must_match_metadata(trellis_headers):
    h = trellis_headers[R0]
    with pytest.raises(S.SchemaError, match="layer"):
        S.RankFileSchema.from_header("trellismx_v2/tp2/layer-002-rank-0.safetensors", h["metadata"], h["tensors"])


# ---------- synthetic payloads (shrunken tile count) ----------

TILES = 4


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(C, "matrix_tiles", lambda m, tp=2: TILES)
    monkeypatch.setattr(C, "s0_width", lambda m, tp=2: 8)


def _payload(seed=0, rank=0):
    g = torch.Generator().manual_seed(seed)
    rates = torch.randint(0, 5, (C.NUM_EXPERTS, 3), generator=g, dtype=torch.int64).to(torch.uint8)
    t: dict[str, torch.Tensor] = {"expert_rates_u8": rates}
    groups = []
    for mi, m in enumerate(C.MATRICES):
        for r in C.RATES:
            ids = torch.nonzero(rates[:, mi] == C.RATE_CODE[r]).flatten().to(torch.int32)
            if ids.numel() == 0:
                continue
            groups.append(S.RateGroup(r, m, ids.numel()))
            t[f"{r}.{m}.expert_ids"] = ids
            t[f"{r}.{m}.trellis"] = torch.randint(0, 256, (ids.numel(), TILES, C.TILE_BYTES[r]), generator=g,
                                                  dtype=torch.int64).to(torch.uint8)
            t[f"{r}.{m}.s0_fp16"] = (torch.rand(ids.numel(), 8, generator=g) + 0.01).half()
    sign = lambda n: (torch.randint(0, 2, n, generator=g) * 2 - 1).half()
    t.update({"gate_up_suh_fp16": sign((C.HIDDEN,)), "down_svh_fp16": sign((C.HIDDEN,)),
              "down_in_signs_fp16": sign((C.NUM_EXPERTS, 8)),
              "moe_sidecar.u_bf16": torch.randn(C.HIDDEN, 32, generator=g).bfloat16(),
              "moe_sidecar.v_bf16": torch.randn(C.HIDDEN, 32, generator=g).bfloat16()})
    for d, (rows, _) in S.DENSE_ROWS_COLS.items():
        t[f"dense.{d}.s0_dense_fp16"] = (torch.rand(rows, generator=g) + 0.5).half()
    schema = S.RankFileSchema(1, rank, tuple(groups), (), (), frozenset(t))
    return schema, t


def test_valid_payload_passes(small):
    schema, t = _payload()
    receipt = S.validate_rank_payload(schema, t.__getitem__)
    assert receipt["gain_applied_by_loader"] is False


@pytest.mark.parametrize("break_it,match", [
    (lambda t: t["expert_rates_u8"].__setitem__((0, 0), 7), "outside 0..4"),
    (lambda t: t["down_svh_fp16"].__setitem__(3, 0.5), "sign vector"),
    (lambda t: next(v for k, v in t.items() if k.endswith("s0_fp16")).__setitem__((0, 0), 0.0), "subnormal"),
    (lambda t: next(v for k, v in t.items() if k.endswith("s0_fp16")).__setitem__((0, 1), float("inf")), "non-finite"),
    (lambda t: t["dense.attn.wkv.s0_dense_fp16"].__setitem__(0, 1e-6), "subnormal"),
])
def test_payload_value_errors(small, break_it, match):
    schema, t = _payload()
    break_it(t)
    with pytest.raises(S.SchemaError, match=match):
        S.validate_rank_payload(schema, t.__getitem__)


@pytest.mark.parametrize("call", [S.validate_rank_payload, S.build_decoder_tensors])
def test_expert_ids_must_be_int32_vector(small, call):
    schema, t = _payload()
    k = next(k for k in t if k.endswith(".gate.expert_ids"))
    t[k] = t[k].float() + 0.5  # would truncate to the same ids if cast first
    with pytest.raises(S.SchemaError, match="int32"):
        call(schema, t.__getitem__)


def test_payload_detects_unsorted_ids(small):
    schema, t = _payload()
    k = next(k for k in t if k.endswith("gate.expert_ids") and t[k].numel() > 1)
    ids = t[k].clone()
    ids[0], ids[1] = ids[1], ids[0]
    t[k] = ids
    with pytest.raises(S.SchemaError, match="ascending"):
        S.validate_rank_payload(schema, t.__getitem__)


def _flip_rate(t):
    """Change one expert's gate rate code without moving its codes: the rate column now lies."""
    k = next(k for k in t if k.endswith(".gate.expert_ids"))
    e = int(t[k][0])
    t["expert_rates_u8"] = t["expert_rates_u8"].clone()
    t["expert_rates_u8"][e, 0] = (int(t["expert_rates_u8"][e, 0]) + 1) % 5


def _steal_id(t):
    """Group b also claims group a's first expert (still ascending, same count): a duplicate owner."""
    a, b = [k for k in t if k.endswith(".gate.expert_ids")][:2]
    t[b] = torch.sort(torch.cat([t[b][1:], t[a][:1]])).values


def test_payload_detects_id_rate_mismatch(small):
    schema, t = _payload()
    _flip_rate(t)
    with pytest.raises(S.SchemaError, match="disagrees with expert_rates_u8"):
        S.validate_rank_payload(schema, t.__getitem__)


def test_payload_detects_duplicate_owner(small):
    schema, t = _payload()
    _steal_id(t)
    with pytest.raises(S.SchemaError, match="repeats an expert"):
        S.validate_rank_payload(schema, t.__getitem__)


@pytest.mark.parametrize("break_it", [_flip_rate, _steal_id])
def test_decoder_refuses_inconsistent_payload(small, break_it):
    schema, t = _payload()
    break_it(t)
    with pytest.raises(S.SchemaError):
        S.build_decoder_tensors(schema, t.__getitem__)


def test_decoder_streams_bit_exact(small):
    schema, t = _payload(seed=3)
    dec = S.build_decoder_tensors(schema, t.__getitem__)
    assert dec.offsets_i64.dtype == torch.int64 and (dec.offsets_i64 % 16 == 0).all()
    for mi, m in enumerate(C.MATRICES):
        assert dec.offsets_i64[0, mi] == 0
        for g in schema.groups_for(m):
            ids = t[f"{g.prefix}.expert_ids"].tolist()
            for row, e in enumerate(ids):
                o = int(dec.offsets_i64[e, mi])
                n = TILES * C.TILE_BYTES[g.rate]
                assert torch.equal(dec.streams[mi][o:o + n], t[f"{g.prefix}.trellis"][row].reshape(-1))
                s0 = (dec.s0_gate, dec.s0_up, dec.s0_down)[mi][e]
                assert torch.equal(s0, t[f"{g.prefix}.s0_fp16"][row])  # no gain multiply, no cast
        last = int(dec.offsets_i64[:, mi].argmax())
        end = int(dec.offsets_i64[last, mi]) + TILES * C.TILE_BYTES[C.RATES[int(t['expert_rates_u8'][last, mi])]]
        assert end == dec.streams[mi].numel()
    assert torch.equal(dec.rates_u8, t["expert_rates_u8"])


def test_layer_tables_match_base_config(base_meta):
    cfg = json.loads((base_meta / "config.json").read_text())["text_config"]
    assert tuple(cfg["kv_source_layer_ids"]) == C.KV_SOURCE_LAYERS
    assert tuple(cfg["index_source_layer_ids"]) == C.INDEX_SOURCE_LAYERS
    assert tuple(cfg["engram_layer_ids"]) == C.ENGRAM_LAYERS
    assert cfg["num_hidden_layers"] == C.NUM_LAYERS
