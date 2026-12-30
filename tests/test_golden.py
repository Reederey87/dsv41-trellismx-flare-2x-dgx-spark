"""Golden files of what the controller renders (TODO M-2): both ranks' serving argv, the config it installs and
every unit it writes. A change to any of them shows as a diff here before it reaches a node.
Regenerate after an intended change with UPDATE_GOLDEN=1 uv run pytest tests/test_golden.py."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WINDOW = ROOT / "windows" / "lil-gb10" / "window.sh"
GOLDEN = Path(__file__).resolve().parent / "golden"
CORE = "/home/nvidia/dsv41-flare/cores/entry-{rank}/model.safetensors"
KIT = "/home/nvidia/dsv41-flare/kit/0123456789ab"

CASES = {
    "render-rank0.txt": f"render 0 {CORE.format(rank=0)}",
    "render-rank1.txt": f"render 1 {CORE.format(rank=1)}",
    "config.toml": "config_text",
    "watchdog.timer": "timer_unit",
    "watchdog.service": "service_unit",
    "recovery.timer": "recovery_timer '2026-12-30 12:00:00 UTC'",
    "recovery.service": f"recovery_service {KIT}",
}


def produce(command: str) -> str:
    body = f'set -euo pipefail; source "{WINDOW}"; KIT={KIT}; SELF=$KIT/window.sh; {command}'
    return subprocess.run(["bash", "-c", body], check=True, capture_output=True, text=True).stdout


@pytest.mark.parametrize("name", sorted(CASES))
def test_rendered_output_matches_its_golden_file(name):
    out = produce(CASES[name])
    path = GOLDEN / name
    if os.environ.get("UPDATE_GOLDEN"):
        path.write_text(out)
    assert out == path.read_text(), f"{name} changed; if intended, regenerate with UPDATE_GOLDEN=1"
