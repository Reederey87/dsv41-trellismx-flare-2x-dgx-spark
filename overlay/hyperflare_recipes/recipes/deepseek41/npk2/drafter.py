# SPDX-License-Identifier: Apache-2.0
"""LocalSpark v4 MTP-D adapter bank for the DSpark drafter (wave 1, W1-11).

What the checkpoint really holds (checked against the files and the author's training code):
- DeepSeek-V4.1's ``mtp.0..2`` tensors are the 3-layer DSpark *block* drafter (block size 5,
  noise token, one parallel pass, Markov head). Flare's recipe serves them as ``dspark``; there is
  no sequential MTP layer to attach a per-step adapter to.
- The shipped bank (``mtp_d_adapters.safetensors``, 6.70 MiB BF16) was trained with no MTP core
  (``run_draft_align.py`` passes no ``mtp_core``): step input ``h + embed(token)``, head without a
  final norm. Its own receipt reports 1.345 tokens per step and ``meets_target_floor: false``.
- ``adapter_model.safetensors`` is the same bank in PEFT layout; its extra
  ``mtp.0.main_proj.lora_*`` is a byte copy of step 1's hidden adapter, not a separate weight.

So the drafter defaults to stock ``dspark`` (MTP-only for positive draft depth). The bank is an
optional, default-off arm: only the per-step hidden adapter has a faithful attachment point
(per block slot, on the head hidden after the final norm, before the vocabulary projection). The
``pre_mtp0`` tap adapter has none in DSpark and is refused. Whether the arm helps is measured in
W3-21 (proposal-logit parity) and W4-12 (acceptance A/B), never assumed. Retraining the bank against
the real DSpark core on the author's OPD/QAD dataset is the alternative if it does not.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import contract as C

BANK_FILE = "mtp_d_adapters.safetensors"
PEFT_FILE = "adapter_model.safetensors"
MANIFEST_FILE = "mtp_d_manifest.json"
CONFIG_FILE = "adapter_config.json"

# The pinned adapter manifest (HF main a80196e8; also in recipes/inputs.lock.json). It lists the
# hashes of the three other files, so pinning it pins the whole bank.
MTP_D_MANIFEST_SHA256 = "2d11f415b827130717544cbf601cc6827917bb6159c205889ef0710527a14192"
BANK_FILES = frozenset({BANK_FILE, PEFT_FILE, CONFIG_FILE})

NUM_STEPS = 7
HIDDEN_RANK, HIDDEN_ALPHA = 32, 64.0
TAP_RANK, TAP_ALPHA = 16, 32.0
NORM_EPS = 1e-20

BANK_SHAPES = {
    "mtp_hidden_lora.lora_A": [NUM_STEPS, HIDDEN_RANK, C.HIDDEN],
    "mtp_hidden_lora.lora_B": [NUM_STEPS, C.HIDDEN, HIDDEN_RANK],
    "mtp_hidden_norm.delta_weight": [NUM_STEPS, C.HIDDEN],
    "pre_mtp0_tap.lora.lora_A": [NUM_STEPS, TAP_RANK, C.HIDDEN],
    "pre_mtp0_tap.lora.lora_B": [NUM_STEPS, C.HIDDEN, TAP_RANK],
    "pre_mtp0_tap.norm.delta_weight": [NUM_STEPS, C.HIDDEN],
}
BANK_METADATA = {
    "adapter_type": "mtp_d_step_indexed", "alignment_method": "hsm_hsgd_mtp_d", "codec": C.CODEC,
    "codec_lock_sha256": C.LOCK_SHA256, "hidden_size": str(C.HIDDEN), "num_steps": str(NUM_STEPS),
    "schema_version": C.SCHEMA, "student_artifact_sha256": C.STUDENT_MANIFEST_SHA256,
    "tap_placement": "pre_mtp0", "tap_stage_idx": "0",
}


class DrafterError(C.ContractError):
    """The adapter bank is missing, unbound or cannot be attached as asked."""


class AdapterMode(str, Enum):
    OFF = "off"        # stock dspark (default)
    HIDDEN = "hidden"  # per-slot hidden adapter before the head


def _sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


@dataclass(frozen=True)
class MtpDAdapterBank:
    hidden_a: torch.Tensor   # [7, 32, H]
    hidden_b: torch.Tensor   # [7, H, 32]
    hidden_norm: torch.Tensor  # [7, H] delta on a unit base weight
    tap_a: torch.Tensor
    tap_b: torch.Tensor
    tap_norm: torch.Tensor
    files_sha256: dict

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in
                   (self.hidden_a, self.hidden_b, self.hidden_norm, self.tap_a, self.tap_b, self.tap_norm))

    @classmethod
    def load(cls, directory: str | Path, *, verify_peft_copy: bool = True) -> MtpDAdapterBank:
        d = Path(directory)
        raw = (d / MANIFEST_FILE).read_bytes()
        if hashlib.sha256(raw).hexdigest() != MTP_D_MANIFEST_SHA256:
            raise DrafterError(f"{MANIFEST_FILE} is not the pinned adapter manifest")
        manifest = json.loads(raw)
        if set(manifest.get("files", {})) != BANK_FILES:
            raise DrafterError(f"{MANIFEST_FILE} must list exactly {sorted(BANK_FILES)}")
        cfg = manifest["config"]
        want = {"hidden_size": C.HIDDEN, "num_steps": NUM_STEPS, "hidden_lora_rank": HIDDEN_RANK,
                "hidden_lora_alpha": HIDDEN_ALPHA, "tap_lora_rank": TAP_RANK, "tap_lora_alpha": TAP_ALPHA,
                "norm_eps": NORM_EPS, "tap_placement": "pre_mtp0"}
        for k, v in want.items():
            if cfg.get(k) != v:
                raise DrafterError(f"{MANIFEST_FILE} config {k}={cfg.get(k)!r}, expected {v!r}")
        digests = {MANIFEST_FILE: MTP_D_MANIFEST_SHA256}
        for fname in sorted(BANK_FILES):
            info = manifest["files"][fname]
            got = _sha256(d / fname)
            if got != info["sha256"] or (d / fname).stat().st_size != info["bytes"]:
                raise DrafterError(f"{fname}: sha256/size differ from {MANIFEST_FILE}")
            digests[fname] = got
        config = json.loads((d / CONFIG_FILE).read_text())
        for doc, label in ((manifest, MANIFEST_FILE), (config, CONFIG_FILE)):
            if doc.get("student_artifact_sha256") != C.STUDENT_MANIFEST_SHA256:
                raise DrafterError(f"{label} is bound to another student checkpoint")
            if doc.get("codec_lock_sha256") != C.LOCK_SHA256:
                raise DrafterError(f"{label} is bound to another codec lock")
        want_cfg = {"peft_type": "LORA", "r": HIDDEN_RANK, "lora_alpha": HIDDEN_ALPHA, "use_rslora": False,
                    "use_dora": False, "mtp_d_num_steps": NUM_STEPS, "tap_placement": "pre_mtp0",
                    "tap_lora_rank": TAP_RANK, "tap_lora_alpha": TAP_ALPHA, "codec": C.CODEC,
                    "trellismx_v2_schema": C.SCHEMA}
        for k, v in want_cfg.items():
            if config.get(k) != v:
                raise DrafterError(f"{CONFIG_FILE} {k}={config.get(k)!r}, expected {v!r}")
        with safe_open(str(d / BANK_FILE), framework="pt", device="cpu") as fh:
            meta = dict(fh.metadata() or {})
            for k, v in BANK_METADATA.items():
                if meta.get(k) != v:
                    raise DrafterError(f"{BANK_FILE} metadata {k}={meta.get(k)!r}, expected {v!r}")
            if set(fh.keys()) != set(BANK_SHAPES):
                raise DrafterError(f"{BANK_FILE}: tensors {sorted(fh.keys())} != {sorted(BANK_SHAPES)}")
            t = {k: fh.get_tensor(k) for k in BANK_SHAPES}
        for k, shape in BANK_SHAPES.items():
            if t[k].dtype != torch.bfloat16 or list(t[k].shape) != shape or not torch.isfinite(t[k].float()).all():
                raise DrafterError(f"{BANK_FILE}: {k} is {t[k].dtype}{list(t[k].shape)}, expected finite bf16{shape}")
        bank = cls(t["mtp_hidden_lora.lora_A"], t["mtp_hidden_lora.lora_B"], t["mtp_hidden_norm.delta_weight"],
                   t["pre_mtp0_tap.lora.lora_A"], t["pre_mtp0_tap.lora.lora_B"], t["pre_mtp0_tap.norm.delta_weight"],
                   digests)
        if bank.nbytes >= C.MTP_D_MAX_BYTES:
            raise DrafterError(f"adapter bank {bank.nbytes} B >= {C.MTP_D_MAX_BYTES} B budget")
        if verify_peft_copy:
            bank._verify_peft(d / PEFT_FILE)
        return bank

    def _verify_peft(self, path: Path) -> None:
        """The PEFT file must be the same bank; its main_proj LoRA must equal step 1."""
        p = "base_model.model."
        with safe_open(str(path), framework="pt", device="cpu") as fh:
            keys = set(fh.keys())
            pairs = []
            for s in range(NUM_STEPS):
                n = s + 1
                pairs += [
                    (f"{p}mtp.step_{n}.hidden_proj.lora_A.weight", self.hidden_a[s]),
                    (f"{p}mtp.step_{n}.hidden_proj.lora_B.weight", self.hidden_b[s]),
                    (f"{p}mtp.step_{n}.hidden_norm.delta_weight", self.hidden_norm[s]),
                    (f"{p}mtp.0.global_kv_tap.step_{n}.bridge.lora_A.weight", self.tap_a[s]),
                    (f"{p}mtp.0.global_kv_tap.step_{n}.bridge.lora_B.weight", self.tap_b[s]),
                    (f"{p}mtp.0.global_kv_tap.step_{n}.in_norm.delta_weight", self.tap_norm[s]),
                ]
            pairs += [(f"{p}mtp.0.main_proj.lora_A.weight", self.hidden_a[0]),
                      (f"{p}mtp.0.main_proj.lora_B.weight", self.hidden_b[0])]
            if keys != {k for k, _ in pairs}:
                raise DrafterError(f"{PEFT_FILE}: unexpected tensor set")
            for k, ref in pairs:
                got = fh.get_tensor(k)
                if got.dtype != ref.dtype or got.shape != ref.shape or not torch.equal(got.view(torch.int16),
                                                                                       ref.view(torch.int16)):
                    raise DrafterError(f"{PEFT_FILE}: {k} differs from the stacked bank (bitwise)")

    # Reference math, following the training code's dtype path (TrellisMX-v2 qad/mtp_d_adapters.py):
    # RMS norm and its (1 + delta) weight in fp32, cast back to the input dtype; both LoRA matmuls,
    # the alpha/r scale and the residual add in the input dtype. Steps are 1-indexed.
    @staticmethod
    def _step(step: int) -> int:
        if not 1 <= step <= NUM_STEPS:
            raise DrafterError(f"draft step {step} outside 1..{NUM_STEPS}")
        return step - 1

    @staticmethod
    def _apply(h: torch.Tensor, delta: torch.Tensor, a: torch.Tensor, b: torch.Tensor, scale: float) -> torch.Tensor:
        xf = h.float()
        n = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + NORM_EPS) * (1.0 + delta.float())).to(h.dtype)
        low = F.linear(n, a.to(h.dtype))
        return h + F.linear(low, b.to(h.dtype)) * scale

    def hidden(self, h: torch.Tensor, step: int) -> torch.Tensor:
        """h_d = h + (alpha/r) * B_d (A_d RMS_d(h)); applied to the draft hidden before the head."""
        i = self._step(step)
        return self._apply(h, self.hidden_norm[i], self.hidden_a[i], self.hidden_b[i], HIDDEN_ALPHA / HIDDEN_RANK)

    def tap(self, h: torch.Tensor, step: int) -> torch.Tensor:
        """The pre_mtp0 bridge, for parity tests against the training code only (no serving use)."""
        i = self._step(step)
        return self._apply(h, self.tap_norm[i], self.tap_a[i], self.tap_b[i], TAP_ALPHA / TAP_RANK)


@dataclass(frozen=True)
class DrafterPlan:
    """What the recipe builds: stock dspark, optionally with the per-slot hidden adapter."""

    method: str
    mode: AdapterMode
    mtp_only: bool
    draft_depth: int
    block_size: int
    slot_steps: tuple[int, ...]  # adapter step used for each DSpark block slot (empty when OFF)


def plan_drafter(mode: AdapterMode | str = AdapterMode.OFF, *, draft_depth: int = 7,
                 block_size: int | None = None, include_no_mtp: bool = False,
                 tap: bool = False) -> DrafterPlan:
    """Validate a drafter configuration. MTP-only is the default for positive draft depth.

    Flare's DSpark runtime proposes ``max(1, draft_tokens)`` slots per block unless a block size is
    passed explicitly (hyperflare_recipes/components/dspark.py at the pinned recipes commit), and
    the DS41 bootstrap passes none. So the block defaults to the draft depth, not to the config's
    ``dspark_block_size`` (5). Slot s maps to adapter step s+1; slots past step 7 get none (0)."""
    mode = AdapterMode(mode)
    if tap:
        raise DrafterError("the pre_mtp0 tap adapter has no attachment point in the DSpark block drafter")
    if draft_depth < 0:
        raise DrafterError("draft depth must be >= 0")
    block_size = max(1, draft_depth) if block_size is None else block_size
    if block_size < 1:
        raise DrafterError("block size must be >= 1")
    steps: tuple[int, ...] = ()
    if mode is AdapterMode.HIDDEN:
        if draft_depth == 0:
            raise DrafterError("adapter arm needs a positive draft depth")
        # Slot s of a block maps to step s+1; slots past the trained steps get no adapter (0).
        steps = tuple(s + 1 if s < NUM_STEPS else 0 for s in range(block_size))
    return DrafterPlan("dspark", mode, mtp_only=draft_depth > 0 and not include_no_mtp,
                       draft_depth=draft_depth, block_size=block_size, slot_steps=steps)
