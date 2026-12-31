"""Graph-selection report for a two-rank Flare core (TODO P0-2).

Reads the `flare inspect --all --json --rank N` output of each rank and replays Flare's load-time
graph selection (helios/src/runtime_core/selection.rs: `speculation`, the `retain` filters, the depth
dedupe and the generation-geometry checks) for each MTP draft limit and concurrency. A limit passes only
when every rule holds on both ranks and the selected catalogs match. Stdlib only:

    uv run python tools/graph_report.py RANK0.json RANK1.json [--drafts 7,5,3] [--concurrency 8,16] [--json OUT]

Before replaying selection, each catalog is validated against the per-graph invariants of
selection.rs that the JSON carries (an invalid graph fails the whole load in Flare, it is not filtered).

Both files must come from one signed core (equal `core.envelope_sha256`, model identity, selected
deployment, TP2 cluster), as Flare's rank-zero plan check requires (flare-cli distribution.rs
`verify_local_core`).

Known gaps (reported, never guessed): see LIMITATIONS; they are also written into the report and JSON.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

LIFECYCLE = ("init", "restore", "snapshot", "resume")
FACT_KEYS = ("codec_layout", "grammar_delivery", "persistent_workers", "async_transfers", "external_extents",
             "DEVICE_POOL", "tuning_graphs", "proxy_abi")
EMPTY = (None, False, 0, "", [], {})
LANES = 64  # REQUEST_LANES
TEXT_KINDS = ("init", "restore", "snapshot", "resume", "prefill", "terminal_prefill", "scored_prefill", "decode",
              "speculative", "mixed", "vision")
LIMITATIONS = (
    ("inspect JSON gives packed_tokens, not the raw packed capacity (batch x width when it is 0; prefill +"
    " (batch-1) x width for mixed graphs), so a zero raw capacity, which Flare rejects for speculative and"
    " batch-2+ prefill graphs and requires elsewhere, cannot be seen"),
    ("the execution completion-token capacity is not in the JSON, so speculative and mixed widths are checked"
    " for >= 1 only, not against that upper bound"),
    ("confidence widths, output and tuned bindings are not in the JSON: the cross-rank catalog check covers"
    " graph shapes only"),
    "diffusion and audio graph families are not modelled and fail the report",
    ("a PASS is necessary, not sufficient; 'max depth by batch' is the deepest retained packed graph per batch,"
    " not a scheduler simulation"),
)


class Infeasible(Exception):
    pass


def validate_widths(widths: list, what: str) -> None:
    """scheduler/speculation.rs `validate_widths`."""
    if widths and (widths[0] != 1 or any(a >= b for a, b in itertools.pairwise(widths))
                   or any(not isinstance(w, int) or w <= 0 for w in widths)):
        raise Infeasible(f"{what}: speculative widths must be sorted unique positive integers including 1")


def validate(doc: dict) -> None:
    """The per-graph checks of selection.rs (v0.7.11 ~lines 380-470; v0.8.0 only adds the encode graph kind,
    which text cores do not carry) that the inspect JSON allows."""
    s = doc.get("speculation") or {}
    cap = s.get("token_capacity") or 0
    chunk = (doc.get("model") or {}).get("prefill_chunk_size") or 0
    prepared = execution_max_active(doc)
    pow2 = 1 << max(prepared - 1, 0).bit_length()  # usize::next_power_of_two
    names: set[str] = set()
    for g in graphs_of(doc):
        kind, b, w = g["kind"], g["batch_capacity"], g["token_capacity"]
        if kind not in TEXT_KINDS:
            raise Infeasible(f"graph {g['name']}: kind {kind!r} is not a text graph this report models")
        spec_mixed = kind == "mixed" and g.get("speculation_enabled") is True
        speculative = kind == "speculative" or spec_mixed
        pre = g.get("prefill_capacity", 0)
        problems = []
        if b > pow2:
            problems.append(f"batch {b} above the next power of two of max_active {prepared}")
        if kind == "mixed":
            if not 2 <= b <= LANES:
                problems.append("mixed batch outside 2..64")
            if not (pre >= 64 and pre % 64 == 0 and pre <= chunk):
                problems.append("mixed prefill capacity not a positive multiple of 64 within the prefill chunk")
            if not spec_mixed and w != 1:
                problems.append("non-speculative mixed graph wider than 1")
            if spec_mixed and w < 1:
                problems.append("speculative mixed width below 1")
        elif kind in ("prefill", "terminal_prefill"):
            p = g["packed_tokens"]
            if b == 1:
                if w <= 0 or p != w:  # raw packed capacity 0 reports as batch x width (= width) here
                    problems.append("batch-one prefill needs a positive width and no packed capacity")
            elif not (2 <= b <= LANES and 0 < w <= p and b <= p <= b * w and p >= 64 and p % 64 == 0
                      and p <= chunk):
                problems.append("packed prefill geometry invalid")
        elif kind in ("scored_prefill", "vision"):
            if not (b == 1 and w > 0):
                problems.append(f"{kind} graph must have batch 1 and a positive width")
        elif kind != "speculative" and not (1 <= b <= LANES and w == 1):
            problems.append(f"{kind} graph must have batch 1..64 and width 1")
        if g.get("sampling_mode") != "general":
            problems.append(f"unsupported sampling mode {g.get('sampling_mode')!r}")
        if kind != "mixed" and g.get("prefill_capacity", 0) != 0:
            problems.append("prefill capacity on a non-mixed graph")
        if kind == "speculative":
            if not (1 <= b <= LANES and w >= 1):
                problems.append("batch or width out of range")
            if not (b <= g["packed_tokens"] <= b * w):
                problems.append("packed capacity outside batch..batch x width")
            if w > 1 and g["packed_tokens"] > cap:
                problems.append("packed capacity above the speculative token capacity")
            if g.get("speculation_enabled") is False:
                problems.append("speculative graph marked speculation disabled")
        if kind == "mixed" and g.get("speculation_enabled") is None:
            problems.append("mixed graph without a speculation flag")
        if kind == "decode" and g.get("speculation_enabled") is True:
            problems.append("decode graph marked speculative")
        if speculative:
            if g.get("verify_tokens") != w:
                problems.append("verify tokens differ from the width")
            if g.get("draft_tokens") is None:
                problems.append("no draft depth")
            if kind == "speculative" and w == 1 and g.get("draft_tokens") != 0:
                problems.append("width-one speculative graph with a draft depth other than 0")
            if g.get("draft_source") not in ("MTP", "COPY_DRAFT"):
                problems.append("draft source is neither MTP nor COPY_DRAFT")
        elif g.get("draft_tokens") is not None or g.get("verify_tokens") is not None or g.get("draft_source") != "NO_DRAFT":
            problems.append("draft fields on a non-speculative graph")
        if g["name"] in names:
            problems.append("duplicate name")
        names.add(g["name"])
        if problems:
            raise Infeasible(f"invalid or duplicate serving graph variant {g['name']}: {'; '.join(problems)}")


def execution_max_active(doc: dict) -> int:
    """selection.rs uses the rank's execution `max_active` (describe.rs `ranks[].max_active`)."""
    return doc["ranks"][0].get("max_active") or 0


def graphs_of(doc: dict) -> list[dict]:
    ranks = doc.get("ranks") or []
    if len(ranks) != 1 or not isinstance(ranks[0].get("execution_graphs"), list):
        raise SystemExit("expected one rank with execution_graphs (inspect --rank N --all --json)")
    return ranks[0]["execution_graphs"]


def mtp(g: dict) -> bool:
    return g.get("draft_source") == "MTP"


def spec(g: dict) -> bool:
    return g.get("kind") == "speculative" and mtp(g)


def depth_ok(g: dict, drafts: int) -> bool:
    return g.get("draft_tokens") is not None and g["draft_tokens"] <= drafts


def plan(doc: dict, drafts: int, active: int) -> dict:
    """selection.rs `active_slots` + `speculation` with the production flags (adaptive default, no budget)."""
    graphs = graphs_of(doc)
    prepared = execution_max_active(doc)
    if not (1 <= prepared <= 64) or not (1 <= active <= prepared):
        raise Infeasible(f"runtime concurrency must be 1 through the captured maximum {prepared}")
    s = doc.get("speculation") or {}
    widths = list(s.get("widths") or [])
    validate_widths(widths, "captured")
    cap = s.get("token_capacity") or 0
    if widths and cap == 0:
        raise Infeasible("speculative token capacity must be positive")
    fixed_captured = s.get("fixed_width")
    if fixed_captured is not None and fixed_captured not in widths:
        raise Infeasible("fixed verification width is outside the captured widths")
    if any(g.get("draft_source") == "COPY_DRAFT" for g in graphs):  # COPY graphs: keep only MTP-captured widths
        widths = [w for w in widths if any(g["kind"] == "speculative" and mtp(g) and g["token_capacity"] == w
                                           for g in graphs)]
        validate_widths(widths, "MTP")
    if fixed_captured not in widths:
        fixed_captured = None
    maximum = max((g["draft_tokens"] for g in graphs if spec(g) and g.get("draft_tokens") is not None), default=0)
    if drafts > maximum:
        raise Infeasible(f"runtime MTP draft tokens must be 0 through the captured maximum {maximum}")
    adaptive = fixed_captured is None
    spec_max_batch = min((g["batch_capacity"] for g in graphs if spec(g) and g["batch_capacity"] >= active),
                         default=active)
    eligible = sorted({g["token_capacity"] for g in graphs
                       if spec(g) and g["batch_capacity"] <= spec_max_batch and depth_ok(g, drafts)
                       and g["token_capacity"] in widths
                       and (g["token_capacity"] == 1 or g["packed_tokens"] <= cap)})
    fixed = None
    if not (adaptive or drafts == 0 or not widths):
        fixed = fixed_captured
    enabled = drafts > 0 and fixed != 1 and bool(widths)
    fixed = fixed if enabled else None
    if enabled and (all(w == 1 for w in eligible) or (fixed is not None and fixed not in eligible)):
        raise Infeasible("no captured speculative width fits the requested draft depth and fixed width")
    return {"enabled": enabled, "maximum": maximum, "drafts": drafts, "fixed": fixed,
            "widths": widths if enabled else [], "eligible": eligible, "capacity": cap, "active": active}


def within_batch(g: dict, active: int, text_max: int) -> bool:
    if g["kind"].startswith("diffusion"):
        return True  # no diffusion graphs in a text core; not modelled
    if g["kind"] == "vision":
        return g["batch_capacity"] == 1
    multiple = g["kind"] == "mixed" or (g["batch_capacity"] >= 2 and g["kind"] in ("prefill", "terminal_prefill"))
    return g["batch_capacity"] <= text_max and (active >= 2 or not multiple)


def select(doc: dict, drafts: int, active: int) -> tuple[dict, list[dict]]:
    """The retained graph catalog of one rank, after the generation-geometry checks."""
    validate(doc)
    p = plan(doc, drafts, active)
    enabled, widths, fixed, cap = p["enabled"], p["widths"], p["fixed"], p["capacity"]
    graphs = graphs_of(doc)
    text_kind = "speculative" if enabled else "decode"
    text_max = min((g["batch_capacity"] for g in graphs
                    if g["kind"] == text_kind and (not enabled or mtp(g)) and g["batch_capacity"] >= active),
                   default=active)

    def keep(g: dict) -> bool:
        kind = g["kind"]
        if not within_batch(g, active, text_max):
            return False
        if g.get("speculation_enabled") is not None and g["speculation_enabled"] != enabled:
            return False
        if kind == "decode" and enabled:
            return False
        if (kind == "speculative" or (kind == "mixed" and enabled)) and not (
                enabled and mtp(g) and depth_ok(g, drafts) and g["token_capacity"] in widths
                and (g["token_capacity"] == 1 or fixed is None or g["token_capacity"] == fixed)):
            return False
        return not (kind == "speculative" and g["token_capacity"] != 1 and g["packed_tokens"] > cap)

    kept = [g for g in graphs if keep(g)]

    def key(g: dict) -> tuple:
        return (g["kind"], g["batch_capacity"], g["token_capacity"], g["packed_tokens"],
                g.get("prefill_capacity", 0), g.get("sampling_mode"))

    deepest: dict[tuple, int] = {}
    for g in kept:
        if g.get("draft_tokens") is not None:
            deepest[key(g)] = max(deepest.get(key(g), g["draft_tokens"]), g["draft_tokens"])
    kept = [g for g in kept if g.get("draft_tokens") is None or deepest[key(g)] == g["draft_tokens"]]

    def has(kind: str, batch: int | None = None) -> bool:
        return any(g["kind"] == kind and (batch is None or g["batch_capacity"] == batch)
                   and (kind != "speculative" or g["token_capacity"] == 1) for g in kept)

    tail = "speculative" if enabled else "decode"
    for kind in (*LIFECYCLE, tail):
        if not has(kind):
            raise Infeasible(f"lacks {kind} graph within selected generation geometry")
    lifecycle_batches = sorted({g["batch_capacity"] for g in kept if g["kind"] in LIFECYCLE})
    for b in lifecycle_batches:
        for kind in (*LIFECYCLE, tail):
            if not has(kind, b):
                raise Infeasible(f"lacks {kind} graph for batch {b} within selected generation geometry")
    if enabled:
        batches = set(lifecycle_batches) | {g["batch_capacity"] for g in kept
                                            if g["kind"] == "speculative" and g["token_capacity"] == 1}
        for b in sorted(batches):
            if b * 2 <= cap and not any(g["kind"] == "speculative" and g["batch_capacity"] == b
                                        and g["token_capacity"] > 1 for g in kept):
                raise Infeasible(f"lacks speculative graph for batch {b} within selected generation geometry")
    return p, kept


def shape(g: dict) -> tuple:
    return (g["name"], g["kind"], g.get("sampling_mode"), g["batch_capacity"], g["token_capacity"],
            g.get("prefill_capacity", 0), g["packed_tokens"], g.get("draft_tokens"), g.get("verify_tokens"),
            g.get("draft_source"))


def selected_depths(kept: list[dict]) -> dict[int, int]:
    """Per batch: the deepest retained packed speculative graph (an upper bound on what runs, not a schedule)."""
    out: dict[int, int] = {}
    for g in kept:
        if g["kind"] == "speculative" and g["token_capacity"] > 1 and g.get("draft_tokens") is not None:
            out[g["batch_capacity"]] = max(out.get(g["batch_capacity"], 0), g["draft_tokens"])
    return dict(sorted(out.items()))


def identity(doc: dict) -> dict:
    core = doc.get("core") or {}
    selected = [d.get("id") for d in doc.get("deployments") or [] if d.get("selected")]
    return {"envelope_sha256": core.get("envelope_sha256"), "signatures_verified": core.get("signatures_verified"),
            "tensor_parallel": core.get("tensor_parallel"), "cluster": core.get("cluster"),
            "model_identity": doc.get("model_identity"), "deployment": selected}


def check_pair(docs: list[dict]) -> None:
    """Both ranks of one signed TP2 core (flare-cli distribution.rs `verify_local_core`)."""
    ids = [identity(d) for d in docs]
    for rank, i in enumerate(ids):
        if not i["envelope_sha256"] or i["signatures_verified"] is not True:
            raise Infeasible(f"rank {rank}: no verified signed envelope")
        if i["tensor_parallel"] != 2 or (i["cluster"] or {}).get("world") != 2:
            raise Infeasible(f"rank {rank}: not a two-rank (TP2) deployment")
        if len(i["deployment"]) != 1 or not i["model_identity"]:
            raise Infeasible(f"rank {rank}: selected deployment or model identity missing")
    if ids[0] != ids[1]:
        raise Infeasible("the rank files differ in signed core, model, deployment or cluster identity")
    if any(find_keys(d, ("persistent_workers",)) for d in docs):
        raise Infeasible("persistent workers are only supported on single-rank cores")


def evaluate(docs: list[dict], drafts: int, active: int) -> dict:
    row: dict = {"drafts": drafts, "concurrency": active}
    catalogs = []
    try:
        check_pair(docs)
        if len({execution_max_active(d) for d in docs}) != 1:
            raise Infeasible("rank concurrency capacities differ between ranks")
        for rank, doc in enumerate(docs):
            p, kept = select(doc, drafts, active)
            catalogs.append(sorted(shape(g) for g in kept))
            row.setdefault("plan", p)
            row.setdefault("depth_by_batch", selected_depths(kept))
            row.setdefault("graphs", len(kept))
            if rank and catalogs[0] != catalogs[rank]:
                raise Infeasible("selected graph catalogs differ between ranks")
    except Infeasible as e:
        msg = str(e)
        row.update(result="FAIL", reason=msg if msg.startswith("rank ") or "differ" in msg or "persistent" in msg
                   else f"rank {len(catalogs)}: {msg}")
        return row
    widest = row["depth_by_batch"]
    if widest and max(widest.values()) < drafts:
        row.update(result="PASS-SHALLOWER", reason=f"no graph at depth {drafts}; maximum retained depth is {max(widest.values())}")
    else:
        row.update(result="PASS", reason="")
    return row


def find_keys(node: object, wanted: tuple[str, ...], path: str = "") -> dict[str, list[str]]:
    hits: dict[str, list[str]] = {}
    if isinstance(node, dict):
        for k, v in node.items():
            here = f"{path}.{k}" if path else k
            if k in wanted:
                if v in EMPTY:  # present but empty (inspect always emits these lists): not a declaration
                    continue
                hits.setdefault(k, []).append(here)
            for kk, vv in find_keys(v, wanted, here).items():
                hits.setdefault(kk, []).extend(vv)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            for kk, vv in find_keys(v, wanted, f"{path}[{i}]").items():
                hits.setdefault(kk, []).extend(vv)
    elif isinstance(node, str) and node in wanted:
        hits.setdefault(node, []).append(path)
    return hits


def facts(doc: dict) -> dict:
    graphs = graphs_of(doc)
    rank = doc["ranks"][0]
    kinds: dict[str, int] = {}
    for g in graphs:
        kinds[g["kind"]] = kinds.get(g["kind"], 0) + 1
    spec_graphs = sorted({(g["batch_capacity"], g["token_capacity"], g["packed_tokens"], g.get("draft_tokens"),
                           g.get("verify_tokens"), g.get("draft_source"), g.get("sampling_mode"))
                          for g in graphs if g["kind"] == "speculative"}, key=lambda t: tuple(map(str, t)))
    found = find_keys(doc, FACT_KEYS)
    return {
        "rank": rank.get("rank"),
        "max_active": execution_max_active(doc),
        "contract_max_active": doc.get("model", {}).get("max_active"),
        "prefill_chunk_size": doc.get("model", {}).get("prefill_chunk_size"),
        "snapshots": doc.get("cache", {}).get("snapshots"),
        "speculation": doc.get("speculation"),
        "device_bytes": rank.get("device_bytes"),
        "roce": rank.get("roce"),
        "graph_kinds": dict(sorted(kinds.items())),
        "copy_draft_graphs": sum(g.get("draft_source") == "COPY_DRAFT" for g in graphs),
        "speculative_graphs": [dict(zip(("batch", "width", "packed", "draft_tokens", "verify_tokens", "source",
                                         "sampling"), t, strict=True)) for t in spec_graphs],
        "declared": {k: found.get(k, []) for k in FACT_KEYS},
        "identity": identity(doc),
    }


def markdown(rows: list[dict], fx: list[dict]) -> str:
    out = ["# Graph-selection report (Flare v0.7.11 and v0.8.0 rules)", "",
           "Shape-level replay of the load-time selection. Limitations:", "",
           *[f"- {x}" for x in LIMITATIONS], "",
           "| MTP drafts | Concurrency | Result | Max depth by batch | Graphs kept | Reason |", "|---|---|---|---|---|---|"]
    for r in rows:
        depths = ", ".join(f"B{b}:{d}" for b, d in (r.get("depth_by_batch") or {}).items()) or "-"
        out.append(f"| {r['drafts']} | {r['concurrency']} | {r['result']} | {depths} | {r.get('graphs', '-')} "
                   f"| {r['reason'] or '-'} |")
    for f in fx:
        out += ["", f"## Rank {f['rank']}", "",
                f"- envelope {f['identity']['envelope_sha256']}; deployment {f['identity']['deployment']}",
                f"- max_active {f['max_active']}, prefill chunk {f['prefill_chunk_size']}, snapshots {f['snapshots']}",
                f"- speculation {json.dumps(f['speculation'])}; COPY_DRAFT graphs {f['copy_draft_graphs']}",
                f"- device bytes {f['device_bytes']}; roce {json.dumps(f['roce'])}",
                f"- graph kinds {json.dumps(f['graph_kinds'])}",
                "- declared: " + ", ".join(f"{k} {'populated' if v else 'absent or empty'}" for k, v in f["declared"].items()),
                "", "| Batch | Width | Packed | Draft tokens | Verify tokens | Source | Sampling |",
                "|---|---|---|---|---|---|---|"]
        out += [f"| {g['batch']} | {g['width']} | {g['packed']} | {g['draft_tokens']} | {g['verify_tokens']} "
                f"| {g['source']} | {g['sampling']} |" for g in f["speculative_graphs"]]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("rank0", type=Path)
    ap.add_argument("rank1", type=Path)
    ap.add_argument("--drafts", default="7,5,3")
    ap.add_argument("--concurrency", default="8,16")
    ap.add_argument("--json", type=Path, help="also write the rows and facts as JSON")
    a = ap.parse_args(argv)
    docs = [json.loads(a.rank0.read_text()), json.loads(a.rank1.read_text())]
    for want, d in enumerate(docs):
        got = (d.get("ranks") or [{}])[0].get("rank")
        if got != want:
            raise SystemExit(f"file {want + 1} holds rank {got}, expected rank {want} (pass rank 0 first, then rank 1)")
    rows = [evaluate(docs, d, c) for d in map(int, a.drafts.split(",")) for c in map(int, a.concurrency.split(","))]
    fx = [facts(d) for d in docs]
    sys.stdout.write(markdown(rows, fx))
    if a.json:
        a.json.write_text(json.dumps({"limitations": LIMITATIONS, "rows": rows, "facts": fx}, indent=2, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
