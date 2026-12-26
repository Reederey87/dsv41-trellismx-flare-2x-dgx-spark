"""Shared fixtures. Real-input tests read ``DSV41_INPUTS`` (default: ../inputs-isolated next to the
kit checkout) and skip when it is absent; synthetic tests always run."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1]
INPUTS = Path(os.environ.get("DSV41_INPUTS", KIT.parent / "inputs-isolated"))


def _need(rel: str) -> Path:
    p = INPUTS / rel
    if not p.exists():
        pytest.skip(f"real input {p} not present")
    return p


@pytest.fixture(scope="session")
def trellis_headers() -> dict:
    return json.loads(_need("headers/trellis-main.json").read_text())["files"]


@pytest.fixture(scope="session")
def base_headers() -> dict:
    return {f: v["tensors"] for f, v in json.loads(_need("headers/base-8108c1f4.json").read_text())["files"].items()}


@pytest.fixture(scope="session")
def trainable_index() -> dict:
    return json.loads(_need("vetted/student_trainable/student_trainable.index.json").read_text())


@pytest.fixture(scope="session")
def inputs_dir() -> Path:
    _need("headers")
    return INPUTS


@pytest.fixture(scope="session")
def hf_main() -> Path:
    return _need("hf-main")


@pytest.fixture(scope="session")
def base_meta() -> Path:
    return _need("base-meta")


@pytest.fixture(scope="session")
def inputs_lock() -> dict:
    return json.loads((KIT / "recipes" / "inputs.lock.json").read_text())


TRELLISMX_PIN = "92b831ce5bcd8fea5ab3c64108f2441a340fb102"


@pytest.fixture(scope="session")
def trellismx_clone() -> Path:
    """The TrellisMX-v2 source clone at the pinned commit (read-only reference for parity tests)."""
    import subprocess
    p = Path(os.environ.get("DSV41_TRELLISMX", KIT.parent.parent / "TrellisMX-v2"))
    if not (p / "qad" / "mtp_d_adapters.py").is_file():
        pytest.skip(f"TrellisMX-v2 clone {p} not present")
    head = subprocess.run(["git", "-C", str(p), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    if head.stdout.strip() != TRELLISMX_PIN:
        pytest.skip(f"TrellisMX-v2 clone is not at the pinned commit {TRELLISMX_PIN[:8]}")
    st = subprocess.run(["git", "-C", str(p), "status", "--porcelain", "--", "qad"], capture_output=True, text=True,
                        check=False)
    if st.returncode:
        pytest.skip(f"cannot tell whether the TrellisMX-v2 clone is clean: {st.stderr.strip()}")
    if st.stdout.strip():
        pytest.skip("TrellisMX-v2 clone has local changes under qad/; parity needs the pinned source")
    return p
