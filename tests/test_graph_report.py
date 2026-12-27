"""The graph-selection replay (TODO P0-2) on synthetic catalogs shaped like a DeepSeek V4.1 TP2 core."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("graph_report", ROOT / "tools" / "graph_report.py")
gr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gr)

BATCHES = (1, 2, 4, 8, 16)


def g(name, kind, batch, width=1, depth=None, source="NO_DRAFT", packed=None, prefill=0):
    spec_graph = kind == "speculative"
    return {"name": name, "kind": kind, "sampling_mode": "general", "batch_capacity": batch, "token_capacity": width,
            "packed_tokens": packed if packed is not None else batch * width, "prefill_capacity": prefill,
            "draft_tokens": depth, "verify_tokens": width if spec_graph else None, "draft_source": source,
            "speculation_enabled": None}


def core(rank=0, depths=(7,), max_active=16, capacity=128):
    graphs = [g("prefill6144", "prefill", 1, 6144)]
    for b in (b for b in BATCHES if b <= max_active):
        graphs += [g(f"{k}{b}", k, b) for k in gr.LIFECYCLE]
        graphs.append(g(f"spec{b}x1", "speculative", b, 1, 0, "MTP"))  # width one carries depth 0 (selection.rs)
        for d in depths:
            graphs.append(g(f"spec{b}x8d{d}", "speculative", b, 8, d, "MTP", packed=min(b * 8, capacity)))
    return {"model": {"max_active": max_active, "prefill_chunk_size": 6144}, "cache": {"snapshots": 589},
            "core": {"envelope_sha256": "ab" * 32, "signatures_verified": True, "tensor_parallel": 2,
                     "cluster": {"world": 2, "export_id": "e1"}},
            "model_identity": {"name": "deepseek-v4.1"}, "deployments": [{"id": "gb10-tp2", "selected": True}],
            "speculation": {"widths": [1, 2, 3, 4, 5, 6, 7, 8], "fixed_width": None, "token_capacity": capacity},
            "contract": {"cache": {"codec_layout": None}},
            "ranks": [{"rank": rank, "max_active": max_active, "execution_graphs": graphs, "async_transfers": [],
                       "tuning_graphs": [], "persistent_workers": [], "external_extents": [],
                       "roce": {"proxy_abi": 15}, "device_bytes": 1}]}


def row(docs, drafts, active):
    return gr.evaluate(docs, drafts, active)


def test_production_depth_passes_at_both_concurrencies():
    docs = [core(0), core(1)]
    for c in (8, 16):
        r = row(docs, 7, c)
        assert r["result"] == "PASS", r
        assert set(r["depth_by_batch"].values()) == {7}


def test_a_shallower_limit_without_its_own_ladder_fails_like_flare():
    r = row([core(0), core(1)], 5, 8)
    assert r["result"] == "FAIL" and "no captured speculative width fits" in r["reason"]


def test_a_captured_shallower_ladder_is_selected_and_the_deepest_fitting_depth_wins():
    docs = [core(0, depths=(7, 5)), core(1, depths=(7, 5))]
    r5 = row(docs, 5, 8)
    assert r5["result"] == "PASS" and set(r5["depth_by_batch"].values()) == {5}
    r3 = row(docs, 3, 8)
    assert r3["result"] == "FAIL"


def test_concurrency_above_the_captured_maximum_fails():
    r = row([core(0, max_active=8), core(1, max_active=8)], 7, 16)
    assert r["result"] == "FAIL" and "captured maximum 8" in r["reason"]


def test_drafts_above_the_captured_maximum_fail():
    r = row([core(0), core(1)], 9, 8)
    assert r["result"] == "FAIL" and "captured maximum 7" in r["reason"]


def test_a_missing_wide_graph_for_a_lifecycle_batch_fails():
    doc = core(0)
    doc["ranks"][0]["execution_graphs"] = [x for x in doc["ranks"][0]["execution_graphs"] if x["name"] != "spec4x8d7"]
    r = row([doc, core(1)], 7, 8)
    assert r["result"] == "FAIL" and "speculative graph for batch 4" in r["reason"]


def test_a_missing_lifecycle_graph_fails():
    doc = core(0)
    doc["ranks"][0]["execution_graphs"] = [x for x in doc["ranks"][0]["execution_graphs"] if x["name"] != "restore2"]
    r = row([doc, core(1)], 7, 8)
    assert r["result"] == "FAIL" and "restore graph for batch 2" in r["reason"]


def test_catalogs_that_differ_between_ranks_fail():
    other = core(1)
    other["ranks"][0]["execution_graphs"].append(g("prefill4096", "prefill", 1, 4096))
    r = row([core(0), other], 7, 8)
    assert r["result"] == "FAIL" and "differ between ranks" in r["reason"]


def test_packed_capacity_above_the_token_capacity_fails_the_whole_load():
    doc = core(0, capacity=24)  # B16 x 8 = 128 packed rows > 24: Flare rejects the catalog, it does not filter
    for x in doc["ranks"][0]["execution_graphs"]:
        if x["name"] == "spec16x8d7":
            x["packed_tokens"] = 128
    other = copy.deepcopy(doc)
    other["ranks"][0]["rank"] = 1
    r = row([doc, other], 7, 16)
    assert r["result"] == "FAIL" and "above the speculative token capacity" in r["reason"]


def mutate(fn):
    docs = [core(0), core(1)]
    for d in docs:
        fn(d)
    return row(docs, 7, 8)


def first(doc, name):
    return next(x for x in doc["ranks"][0]["execution_graphs"] if x["name"] == name)


def test_invalid_graph_variants_fail_like_flare():
    cases = [
        (lambda d: first(d, "spec4x1").update(draft_tokens=7), "depth other than 0"),
        (lambda d: first(d, "spec4x8d7").update(verify_tokens=None), "verify tokens differ"),
        (lambda d: first(d, "spec4x8d7").update(packed_tokens=2), "outside batch"),
        (lambda d: first(d, "init4").update(sampling_mode="sample"), "unsupported sampling mode"),
        (lambda d: first(d, "init4").update(draft_source="MTP"), "draft fields on a non-speculative graph"),
        (lambda d: first(d, "init4").update(name="init2"), "duplicate name"),
        (lambda d: d["speculation"].update(widths=[1, 3, 2, 8]), "sorted unique positive"),
        (lambda d: d["speculation"].update(fixed_width=6, widths=[1, 2, 8]), "outside the captured widths"),
    ]
    for fn, message in cases:
        r = mutate(fn)
        assert r["result"] == "FAIL" and message in r["reason"], (message, r)


def test_more_invalid_graph_variants_fail_like_flare():
    cases = [
        (lambda d: first(d, "init4").update(token_capacity=2), "width 1"),
        (lambda d: first(d, "init4").update(kind="audio_encode"), "not a text graph"),
        (lambda d: d["ranks"][0]["execution_graphs"].append(g("mixed1", "mixed", 1, prefill=64)), "mixed batch"),
        (lambda d: d["ranks"][0]["execution_graphs"].append(
            {**g("mixed2", "mixed", 2, prefill=100), "speculation_enabled": False}), "multiple of 64"),
        (lambda d: d["ranks"][0]["execution_graphs"].append(
            {**g("mixed4", "mixed", 4, 2, prefill=128), "speculation_enabled": False}), "wider than 1"),
        (lambda d: d["ranks"][0]["execution_graphs"].append(g("pp4", "prefill", 4, 16, packed=48)), "packed prefill"),
        (lambda d: first(d, "prefill6144").update(packed_tokens=4096), "no packed capacity"),
    ]
    for fn, message in cases:
        r = mutate(fn)
        assert r["result"] == "FAIL" and message in r["reason"], (message, r)


def test_a_batch_above_the_next_power_of_two_of_max_active_fails():
    docs = [core(0), core(1)]
    for d in docs:  # graphs captured through batch 16, but the execution prepared only 8 slots
        d["ranks"][0]["max_active"] = d["model"]["max_active"] = 8
    r = row(docs, 7, 8)
    assert r["result"] == "FAIL" and "next power of two" in r["reason"], r


def test_the_ranks_must_come_from_one_signed_tp2_core():
    cases = [
        (lambda d: d["core"].update(envelope_sha256="cd" * 32), "differ in signed core"),
        (lambda d: d["core"].update(signatures_verified=False), "no verified signed envelope"),
        (lambda d: d["core"].update(tensor_parallel=1), "not a two-rank"),
        (lambda d: d.update(deployments=[]), "selected deployment"),
        (lambda d: d["ranks"][0].update(persistent_workers=[{"graph": "w"}]), "persistent workers"),
    ]
    for fn, message in cases:
        docs = [core(0), core(1)]
        fn(docs[1])
        r = row(docs, 7, 8)
        assert r["result"] == "FAIL" and message in r["reason"], (message, r)


def test_rank_capacities_must_agree():
    r = row([core(0, max_active=16), core(1, max_active=8)], 7, 8)
    assert r["result"] == "FAIL" and "capacities differ" in r["reason"]


def test_the_files_must_be_rank_0_then_rank_1(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps(core(0)))
    try:
        gr.main([str(p), str(p)])
    except SystemExit as e:
        assert "expected rank 1" in str(e)
    else:
        raise AssertionError("the same rank twice must be refused")


def test_facts_and_markdown(tmp_path):
    docs = [core(0), core(1)]
    p0, p1 = tmp_path / "r0.json", tmp_path / "r1.json"
    p0.write_text(json.dumps(docs[0]))
    p1.write_text(json.dumps(docs[1]))
    out = tmp_path / "report.json"
    assert gr.main([str(p0), str(p1), "--json", str(out)]) == 0
    data = json.loads(out.read_text())
    assert any("completion-token capacity" in x for x in data["limitations"])
    assert [r["result"] for r in data["rows"]] == ["PASS", "PASS", "FAIL", "FAIL", "FAIL", "FAIL"]
    f = data["facts"][0]
    assert f["max_active"] == 16 and f["copy_draft_graphs"] == 0 and f["declared"]["proxy_abi"]
    assert f["declared"]["codec_layout"] == [] and f["declared"]["persistent_workers"] == []
    assert f["declared"]["tuning_graphs"] == [] and f["declared"]["async_transfers"] == []
