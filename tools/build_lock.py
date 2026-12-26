"""Build ``recipes/inputs.lock.json``: every upstream input pinned by full commit and every file by
size + SHA-256 (wave 1, W1-5).

Hugging Face LFS ids are SHA-256 of the content. Small non-LFS files are read from the local
isolated download and must match HF's git blob id for that revision before their SHA-256 is
recorded. The 80 rank files are cross-checked three ways: HF LFS id, the author's manifest and
``SHA256SUMS.txt``. The fetched header files must name the pinned revisions and agree with the HF
tree on every file's size and LFS id; they and the conversion index are pinned by SHA-256 as
evidence. The conversion must come from the pinned ``student_trainable.pt``. Every pinned git
commit must exist in its local clone. Any disagreement aborts.

Usage: uv run python tools/build_lock.py INPUTS_DIR OUT.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "overlay"))
from hyperflare_recipes.recipes.deepseek41.npk2 import contract as C

TRELLIS = "brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-Flare"
TRELLIS_MAIN = "a80196e837f598974a1537c6d5bcd2bc03e7e7bd"
TRELLIS_GB202 = "84c65870dd70ad63b15f30eef707b2ad1cc6908f"
BASE = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
BASE_REV = "8108c1f477ea07125394e8be834696f6f9b13cfe"

# Pinned source trees (full ids). Forks are added from wave 2 on (W2-9).
GIT_PINS = {
    "hyperflare-inference": ("NVIDIA/hyperflare-inference", "v0.7.11", "bf94837e48acaba844eea1718be6f32c2115d4c2"),
    "hyperflare-recipes": ("local-inference-lab/hyperflare-recipes", "4f52e72b (pre-ABI-16, has #597 #659 #706)",
                           "4f52e72b8eeaf6d8e12a2aeae327c400b6f0cb10"),
    "flashinfer": ("local-inference-lab/flashinfer", "fork base candidate, main with #742; #770 under test",
                   "5c91d2427532c145ba40ab4b87d115b28ee61785"),
    "TrellisMX-v2": ("brandonmmusic-max/TrellisMX-v2", "head 2026-12-25", "92b831ce5bcd8fea5ab3c64108f2441a340fb102"),
}
OBSERVED = {  # context only; not inputs of the port
    "local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE@gb10": "72eace019071a3d2d9906598966175448c4d2ce6",
    "allenc87/DeepSeek-V4.1-Flash-1214-TrellisMX-2.35bpw-FLARE-GB10@main": "44d5f0b9643f47d48ec926b7c986d8cf27098f5e",
    "allenc87/DeepSeek-V4.1-Flash-1214-TrellisMX-2.50bpw-FLARE-GB10-TP2@main": "7a9b7a9709b3a35e2d8e24a3e9c107ba83931652",
    "superbolt-labs/DeepSeek-V4.1-Flash-1214-TrellisMX-Flare-2xGB10@gb10": "ab6df52b5913c2bc102656eacf2b243f6a6ce993",
    "brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset@main (dataset)":
        "378c61d2f12f007835570eccc5d8ee359e95874a",
    "deepseek-ai/DeepSeek-V4.1-Flash-1214@main (README-only change after the pin)":
        "1589ebaad349c28fa53ee02584ff0b48c1728522",
}


def sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def git_blob_id(data: bytes) -> str:
    """Git's object id for a blob: what HF reports for a non-LFS file."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # git object id, not a security hash


def tree(repo: str, rev: str) -> dict[str, dict]:
    out = {}
    for f in HfApi().list_repo_tree(repo, revision=rev, recursive=True, expand=True):
        if hasattr(f, "size"):
            out[f.path] = {"size": f.size, "sha256": f.lfs.sha256 if f.lfs else None,
                           "_blob": None if f.lfs else f.blob_id}
    if not out:
        raise SystemExit(f"{repo}@{rev}: empty file tree")
    return out


def fill_small(files: dict[str, dict], local: Path, repo: str, rev: str) -> None:
    """Hash non-LFS files from the local copy, after proving it is HF's blob at ``rev``."""
    for path, info in files.items():
        blob = info.pop("_blob")
        if info["sha256"] is None:
            p = local / path
            if not p.is_file():
                p = Path(HfApi().hf_hub_download(repo, path, revision=rev, local_dir=str(local)))
            data = p.read_bytes()
            if len(data) != info["size"] or git_blob_id(data) != blob:
                raise SystemExit(f"{path}: local copy is not the HF blob at {rev[:8]}")
            info["sha256"] = hashlib.sha256(data).hexdigest()


def git_head(name: str, want: str) -> None:
    clone = Path(__file__).resolve().parents[3] / name
    if not clone.is_dir():
        raise SystemExit(f"{name}: local clone {clone} missing; every git pin must be verified")
    got = subprocess.run(["git", "-C", str(clone), "rev-parse", f"{want}^{{commit}}"], capture_output=True, check=False,
                         text=True).stdout.strip()
    if got != want:
        raise SystemExit(f"{name}: {want} not present in the local clone")


def check_headers(path: Path, repo: str, rev: str, files: dict[str, dict]) -> str:
    """The fetched header file must be for the pinned revision and cover exactly the HF tree's
    safetensors files, each with the tree's size and LFS digest."""
    doc = json.loads(path.read_text())
    if doc.get("repo") != repo or doc.get("revision") != rev or not doc.get("files"):
        raise SystemExit(f"{path.name}: not a header fetch of {repo}@{rev}")
    want = {f for f in files if f.endswith(".safetensors")}
    if set(doc["files"]) != want:
        raise SystemExit(f"{path.name}: header set differs from the HF tree: missing {sorted(want - set(doc['files']))[:3]}, "
                         f"extra {sorted(set(doc['files']) - want)[:3]}")
    for f, h in doc["files"].items():
        if f not in files or h.get("size") != files[f]["size"] or h.get("lfs_sha256") != files[f]["sha256"]:
            raise SystemExit(f"{path.name}: {f} disagrees with the HF tree at {rev[:8]}")
    return sha256(path)


def check_vetted(vdir: Path, idx: dict, pt: dict) -> None:
    """The vetted conversion must come from the pinned .pt, and its index must be self-consistent and
    match the shards on disk: tensors == weight_map keys, weight_map shards == files, per-shard
    tensor counts, sizes and SHA-256."""
    src = idx.get("source", {})
    if (src.get("name"), src.get("sha256"), src.get("bytes")) != ("student_trainable.pt", pt["sha256"], pt["size"]):
        raise SystemExit("vetted conversion does not come from the pinned student_trainable.pt")
    files, wmap = idx.get("files") or {}, idx.get("weight_map") or {}
    if not files:
        raise SystemExit("vetted conversion lists no output files")
    if set(idx.get("tensors") or {}) != set(wmap):
        raise SystemExit("vetted tensors and weight_map keys disagree")
    if set(wmap.values()) != set(files):
        raise SystemExit("vetted weight_map and file list disagree")
    counts = Counter(wmap.values())
    for name, info in files.items():
        p = vdir / name
        if counts[name] != info["tensors"]:
            raise SystemExit(f"vetted {name}: {counts[name]} mapped tensors != recorded {info['tensors']}")
        if p.stat().st_size != info["bytes"] or sha256(p) != info["sha256"]:
            raise SystemExit(f"vetted {name} changed since conversion")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    hf = a.inputs / "hf-main"

    main_files = tree(TRELLIS, TRELLIS_MAIN)
    fill_small(main_files, hf, TRELLIS, TRELLIS_MAIN)
    manifest = json.loads((hf / "trellismx_v2_manifest.json").read_text())
    lock = json.loads((hf / "npk2_lock.json").read_text())
    ranks = C.validate_manifest(manifest)
    C.validate_lock(lock)
    sums = dict(reversed(line.split(maxsplit=1)) for line in (hf / "SHA256SUMS.txt").read_text().splitlines() if line.strip())
    sums = {k.strip(): v for k, v in sums.items()}
    for f in ranks:
        hf_entry = main_files[f.path]
        if not (hf_entry["sha256"] == f.sha256 == sums.get(f.path)) or hf_entry["size"] != f.size:
            raise SystemExit(f"{f.path}: HF / manifest / SHA256SUMS disagree")
    for path, digest in sums.items():
        if path in main_files and main_files[path]["sha256"] != digest:
            raise SystemExit(f"{path}: SHA256SUMS disagrees with HF")

    base_files = tree(BASE, BASE_REV)
    fill_small(base_files, a.inputs / "base-meta", BASE, BASE_REV)

    vetted_path = a.inputs / "vetted/student_trainable/student_trainable.index.json"
    vetted_idx = json.loads(vetted_path.read_text())
    check_vetted(vetted_path.parent, vetted_idx, main_files["student_trainable.pt"])

    evidence = {
        "headers/trellis-main.json": check_headers(a.inputs / "headers/trellis-main.json", TRELLIS, TRELLIS_MAIN, main_files),
        "headers/base-8108c1f4.json": check_headers(a.inputs / "headers/base-8108c1f4.json", BASE, BASE_REV, base_files),
        "vetted/student_trainable/student_trainable.index.json": sha256(vetted_path),
    }

    for name, (_, _, commit) in GIT_PINS.items():
        git_head(name, commit)

    out = {
        "schema": "dsv41-trellismx-flare.inputs-lock.v1",
        "created": "2026-12-26",
        "huggingface": {
            "trellis": {"repo": TRELLIS, "main": TRELLIS_MAIN,
                        "gb202": {"commit": TRELLIS_GB202, "role": "reference only: the RTX PRO 6000 package; "
                                  "not an input of the port, files not enumerated"},
                        "files": dict(sorted(main_files.items()))},
            "base": {"repo": BASE, "revision": BASE_REV, "files": dict(sorted(base_files.items()))},
        },
        "canonical_digests": {
            "trellismx_v2_manifest.json": {"canonical": C.STUDENT_MANIFEST_SHA256, "raw": main_files["trellismx_v2_manifest.json"]["sha256"]},
            "npk2_lock.json": {"canonical": C.LOCK_SHA256, "raw": main_files["npk2_lock.json"]["sha256"]},
        },
        "rank_files": {f.path: {"size": f.size, "sha256": f.sha256} for f in ranks},
        "vetted": {
            "student_trainable.pt": {"source_sha256": vetted_idx["source"]["sha256"], "converter": vetted_idx["converter"],
                                     "pickle_globals": vetted_idx["pickle_audit"]["globals"],
                                     "dropped": vetted_idx["dropped"], "outputs": vetted_idx["files"]},
        },
        "git": {k: {"repo": r, "ref": ref, "commit": c} for k, (r, ref, c) in GIT_PINS.items()},
        "evidence_sha256": evidence,
        "observed_not_inputs": OBSERVED,
        "totals_gib": {
            "rank_files": round(sum(f.size for f in ranks) / 2**30, 3),
            "rank0": round(sum(f.size for f in ranks if f.rank == 0) / 2**30, 3),
            "rank1": round(sum(f.size for f in ranks if f.rank == 1) / 2**30, 3),
            "base": round(sum(v["size"] for v in base_files.values()) / 2**30, 3),
        },
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out["totals_gib"]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
