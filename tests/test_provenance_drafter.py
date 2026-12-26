"""W1-8 provenance map and W1-11 drafter, on the real headers and files when present."""

from __future__ import annotations

import copy
import json
import shutil
import sys

import pytest
import torch
from hyperflare_recipes.recipes.deepseek41.npk2 import contract as C
from hyperflare_recipes.recipes.deepseek41.npk2 import drafter as D
from hyperflare_recipes.recipes.deepseek41.npk2 import provenance as P
from hyperflare_recipes.recipes.deepseek41.npk2 import schema as S

DRAFT = "draft_localspark_v4_mtp7_hsm_hsgd"


def _ranks(th):
    return {k: v for k, v in th.items() if "/tp2/" in k}


@pytest.fixture(scope="module")
def bidx(base_meta):
    return json.loads((base_meta / "model.safetensors.index.json").read_text())["weight_map"]


@pytest.fixture(scope="module")
def pmap(base_headers, trellis_headers, trainable_index, bidx):
    return P.build(base_headers, _ranks(trellis_headers), base_index=bidx, trainable=trainable_index["tensors"],
                   draft=trellis_headers[f"{DRAFT}/mtp_d_adapters.safetensors"]["tensors"])


def test_real_map_rules(pmap):
    t = pmap.by_target()
    # Trained overrides win; base scales of overridden FP8 weights are not loaded.
    assert t["layers.1.attn.wq_b.weight"].source == "rank0"
    assert t["layers.1.attn.wq_b.scale"].shape == (32768, 40)
    assert t["layers.1.attn.wq_a.weight"].dtype == "BF16" and "layers.1.attn.wq_a.scale" not in t
    assert "layers.1.attn.wq_a.scale" in pmap.superseded
    assert t["norm.weight"].file.endswith("layer-039-rank-0.safetensors")
    assert t["layers.39.attn_norm.weight"].dtype == "F32"
    # Untouched base roles.
    for name in ("embed.weight", "head.weight", "mtp.0.main_proj.weight", "layers.1.engram.embed.weight",
                 "layers.5.ffn.gate.bias_vl", "layers.2.attn.compressor.wkv.weight"):
        assert t[name].source == "base", name
    # No routed base expert is served; every target layer has NPK2 payload on both ranks.
    assert not any(".ffn.experts." in k and k.startswith("layers.") for k in t)
    assert all(f"layers.{i}.npk2.rank{r}.expert_rates_u8" in t for i in range(40) for r in range(2))
    s = pmap.summary()
    assert s["by_source"]["draft"] == 6 and s["trainable_crosscheck"] == 430


def test_build_pinned_equals_build(pmap, inputs_dir, inputs_lock):
    ev = inputs_lock["evidence_sha256"]
    want = {**ev, P.BASE_INDEX: inputs_lock["huggingface"]["base"]["files"]["model.safetensors.index.json"]["sha256"]}
    assert want == P.PINNED_EVIDENCE
    assert P.build_pinned(inputs_dir).to_json() == pmap.to_json()


def test_build_pinned_refuses_edited_geometry(inputs_dir, tmp_path):
    """An unchanged-role base tensor with a new shape would pass build(); the pinned digest stops it."""
    for rel in P.PINNED_EVIDENCE:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(inputs_dir / rel, tmp_path / rel)
    doc = json.loads((tmp_path / P.BASE_HEADERS).read_text())
    shard = next(f for f, v in doc["files"].items() if "embed.weight" in v["tensors"])
    doc["files"][shard]["tensors"]["embed.weight"]["shape"] = [129281, 5120]
    (tmp_path / P.BASE_HEADERS).write_text(json.dumps(doc))
    with pytest.raises(P.ProvenanceError, match="SHA-256"):
        P.build_pinned(tmp_path)


def test_missing_rank_file_rejected(base_headers, trellis_headers, bidx):
    ranks = _ranks(trellis_headers)
    ranks.pop("trellismx_v2/tp2/layer-017-rank-1.safetensors")
    with pytest.raises(P.ProvenanceError, match="missing"):
        P.build(base_headers, ranks, base_index=bidx)


def test_base_shape_mismatch_rejected(base_headers, trellis_headers, bidx):
    base = copy.deepcopy(base_headers)
    for f in base.values():
        if "layers.3.ffn_norm.weight" in f:
            f["layers.3.ffn_norm.weight"]["shape"] = [5121]
    with pytest.raises(P.ProvenanceError, match="ffn_norm"):
        P.build(base, _ranks(trellis_headers), base_index=bidx)


def test_duplicate_base_tensor_rejected(base_headers, trellis_headers, bidx):
    base = copy.deepcopy(base_headers)
    base["extra.safetensors"] = {"embed.weight": base[next(f for f in base if "embed.weight" in base[f])]["embed.weight"]}
    with pytest.raises(P.ProvenanceError, match="appears in"):
        P.build(base, _ranks(trellis_headers), base_index=bidx)


def test_unknown_trainable_rejected(base_headers, trellis_headers, trainable_index, bidx):
    tr = dict(trainable_index["tensors"])
    tr["trainable_params.layers.0.attn.mystery.weight"] = {"dtype": "BF16", "shape": [1]}
    with pytest.raises(P.ProvenanceError, match="unexpected"):
        P.build(base_headers, _ranks(trellis_headers), base_index=bidx, trainable=tr)


@pytest.mark.parametrize(("edit", "match"), [
    (lambda tr: tr.pop("router_biases.7"), "missing"),
    (lambda tr: tr.__setitem__("router_biases.99", {"dtype": "float32", "shape": [384]}), "unexpected"),
    (lambda tr: tr.__setitem__("router_biases.3", {"dtype": "float32", "shape": [383]}), "dtype/shape"),
    (lambda tr: tr.__setitem__("trainable_params.layers.4.attn.wkv.weight_master",
                               {"dtype": "bfloat16", "shape": [512, 5121]}), "dtype/shape"),
    (lambda tr: tr.__setitem__("trainable_params.layers.4.ffn.s0_gate", {"dtype": "float32", "shape": [96, 2304]}),
     "dtype/shape"),
])
def test_trainable_inventory_is_exact(base_headers, trellis_headers, trainable_index, bidx, edit, match):
    tr = copy.deepcopy(trainable_index["tensors"])
    edit(tr)
    with pytest.raises(P.ProvenanceError, match=match):
        P.build(base_headers, _ranks(trellis_headers), base_index=bidx, trainable=tr)


def test_base_inventory_bound_to_pinned_index(base_headers, trellis_headers, bidx):
    # Dropping a base tensor that no other rule asks for (an MTP norm) must still fail.
    base = copy.deepcopy(base_headers)
    next(f for f in base.values() if "mtp.2.norm.weight" in f).pop("mtp.2.norm.weight")
    with pytest.raises(P.ProvenanceError, match="missing"):
        P.build(base, _ranks(trellis_headers), base_index=bidx)
    with pytest.raises(P.ProvenanceError, match="required"):
        P.build(base_headers, _ranks(trellis_headers), base_index={})
    moved = dict(bidx)
    moved["embed.weight"] = "model-00099-of-00048.safetensors"
    with pytest.raises(P.ProvenanceError, match="different shard"):
        P.build(base_headers, _ranks(trellis_headers), base_index=moved)


def test_draft_inventory_is_exact(base_headers, trellis_headers, bidx):
    draft = dict(trellis_headers[f"{DRAFT}/mtp_d_adapters.safetensors"]["tensors"])
    draft.pop("pre_mtp0_tap.norm.delta_weight")
    with pytest.raises(P.ProvenanceError, match="six"):
        P.build(base_headers, _ranks(trellis_headers), base_index=bidx, draft=draft)


def test_base_role_without_override_rejected(base_headers, trellis_headers, bidx):
    # Layer 8 has an indexer in the base; dropping its trained overrides must fail (the schema's
    # per-layer rule fires first; provenance has its own "no trained override" check behind it).
    ranks = copy.deepcopy(_ranks(trellis_headers))
    r0 = ranks["trellismx_v2/tp2/layer-008-rank-0.safetensors"]["tensors"]
    for k in [k for k in r0 if "indexer" in k]:
        r0.pop(k)
    with pytest.raises(S.SchemaError, match="must appear exactly on layers"):
        P.build(base_headers, ranks, base_index=bidx)


# ---------- drafter ----------

@pytest.fixture(scope="module")
def bank(hf_main):
    return D.MtpDAdapterBank.load(hf_main / DRAFT)


def test_bank_loads_and_binds(bank, inputs_lock):
    assert bank.nbytes == 7024640 < C.MTP_D_MAX_BYTES
    assert set(bank.files_sha256) == {"mtp_d_adapters.safetensors", "adapter_model.safetensors", "adapter_config.json",
                                      "mtp_d_manifest.json"}
    lock_files = inputs_lock["huggingface"]["trellis"]["files"]
    for name, digest in bank.files_sha256.items():
        assert lock_files[f"{DRAFT}/{name}"]["sha256"] == digest, name


@pytest.mark.parametrize("edit", [
    lambda m: m.__setitem__("student_artifact_sha256", "0" * 64),
    lambda m: m.__setitem__("files", {}),  # an empty file map must not skip the hash checks
])
def test_bank_rejects_edited_manifest(hf_main, tmp_path, edit):
    d = tmp_path / "draft"
    shutil.copytree(hf_main / DRAFT, d)
    m = json.loads((d / D.MANIFEST_FILE).read_text())
    edit(m)
    (d / D.MANIFEST_FILE).write_text(json.dumps(m))
    with pytest.raises(D.DrafterError, match="pinned adapter manifest"):
        D.MtpDAdapterBank.load(d)


def test_bank_rejects_tampered_file(hf_main, tmp_path):
    d = tmp_path / "draft"
    shutil.copytree(hf_main / DRAFT, d)
    with (d / D.BANK_FILE).open("r+b") as fh:
        fh.seek(-1, 2)
        b = fh.read(1)
        fh.seek(-1, 2)
        fh.write(bytes([b[0] ^ 1]))
    with pytest.raises(D.DrafterError, match="sha256"):
        D.MtpDAdapterBank.load(d)


def test_adapter_math_matches_training_code(bank, hf_main, trellismx_clone):
    """Bit-exact against the author's own module (pinned clone), both banks, bf16 and fp32."""
    import importlib.util

    from safetensors.torch import load_file
    spec = importlib.util.spec_from_file_location("tm_mtp_d_adapters", trellismx_clone / "qad" / "mtp_d_adapters.py")
    tm = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = tm
    spec.loader.exec_module(tm)
    ref = tm.MTPDAdapterBank()
    ref.load_state_dict(load_file(str(hf_main / DRAFT / D.BANK_FILE)), strict=True)
    torch.manual_seed(0)
    for dtype in (torch.bfloat16, torch.float32):
        h = torch.randn(3, C.HIDDEN).to(dtype)
        for step in range(1, D.NUM_STEPS + 1):
            assert torch.equal(bank.hidden(h, step), ref.apply_mtp_hidden(h, step)), (dtype, step)
            assert torch.equal(bank.tap(h, step), ref.apply_pre_mtp0(h, step)), (dtype, step)
    assert not torch.equal(bank.hidden(h, 1), h)
    with pytest.raises(D.DrafterError):
        bank.hidden(h, 8)


def test_drafter_plan():
    p = D.plan_drafter()
    assert (p.method, p.mode, p.mtp_only, p.slot_steps) == ("dspark", D.AdapterMode.OFF, True, ())
    # Flare's DSpark block follows the draft depth (7 by default), not the config's block size 5.
    assert D.plan_drafter("hidden").slot_steps == (1, 2, 3, 4, 5, 6, 7)
    assert D.plan_drafter("hidden", draft_depth=1).slot_steps == (1,)
    assert D.plan_drafter("hidden", draft_depth=5).slot_steps == (1, 2, 3, 4, 5)
    assert D.plan_drafter("hidden", draft_depth=9).slot_steps == (1, 2, 3, 4, 5, 6, 7, 0, 0)
    assert D.plan_drafter("hidden", block_size=3).slot_steps == (1, 2, 3)
    assert D.plan_drafter(include_no_mtp=True).mtp_only is False
    assert D.plan_drafter(draft_depth=0).mtp_only is False
    with pytest.raises(D.DrafterError, match="attachment point"):
        D.plan_drafter("hidden", tap=True)
    with pytest.raises(D.DrafterError):
        D.plan_drafter("hidden", draft_depth=0)
