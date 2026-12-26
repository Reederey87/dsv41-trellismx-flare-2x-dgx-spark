"""Install the NPK2 overlay into a hyperflare-recipes checkout at the pinned commit.

Ignition only accepts recipe code under bound package roots (``hyperflare_recipes``), so the kit's
loader and drafter are copied into the recipes tree, and the patches under ``patches/recipes`` are
applied. Refuses a checkout that is not exactly the pinned commit, that has local changes, or that
already has the package. The overlay files and patches are an explicit list, so a missing file
fails instead of being skipped. The package folder is claimed with an exclusive create, so a second
installer stops before writing. On a later failure the installer undoes only its own writes: it
removes the folder it created and reverse-applies its patches (``git apply`` is atomic,
and the reverse refuses a hunk that changed since). Anything it cannot undo is reported, never
forced, so unrelated edits in the checkout are never touched.

Usage: uv run python tools/install_overlay.py RECIPES_CHECKOUT [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
OVERLAY = KIT / "overlay" / "hyperflare_recipes" / "recipes" / "deepseek41" / "npk2"
PATCHES = [KIT / "patches" / "recipes" / "0001-refuse-npk2-snapshot-in-p8-resolver.patch"]
MODULES = ("__init__.py", "contract.py", "schema.py", "provenance.py", "loader.py", "drafter.py")
# Text that must be present after the install: the guard is defined and called on both paths.
GUARDS = {
    "hyperflare_recipes/recipes/deepseek41/trellismx.py": ("def _refuse_npk2_snapshot(",
                                                           "_refuse_npk2_snapshot(Path(snapshot)"),
    "hyperflare_recipes/recipes/deepseek41/weights.py": ("_refuse_npk2_snapshot(_Path(manifest.snapshot)",),
}


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=check)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recipes", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    pin = json.loads((KIT / "recipes" / "inputs.lock.json").read_text())["git"]["hyperflare-recipes"]["commit"]
    head = _git(a.recipes, "rev-parse", "HEAD").stdout.strip()
    if head != pin:
        sys.exit(f"recipes checkout is at {head}, pinned {pin}")
    if _git(a.recipes, "status", "--porcelain").stdout.strip():
        sys.exit("recipes checkout has local changes; use a clean checkout")
    parent = a.recipes / "hyperflare_recipes" / "recipes" / "deepseek41"
    if not (parent / "trellismx.py").is_file():
        sys.exit(f"{a.recipes} is not a hyperflare-recipes checkout (no deepseek41/trellismx.py)")
    dest = parent / "npk2"
    if dest.exists():
        sys.exit(f"{dest} already exists")
    missing = [m for m in MODULES if not (OVERLAY / m).is_file()] + [p.name for p in PATCHES if not p.is_file()]
    if missing:
        sys.exit(f"kit is incomplete: {missing}")
    r = _git(a.recipes, "apply", "--check", *map(str, PATCHES), check=False)
    if r.returncode:
        sys.exit(f"patches do not apply: {r.stderr.strip()}")
    if a.dry_run:
        print(f"ok: would copy {OVERLAY} -> {dest} and apply {[p.name for p in PATCHES]}")
        return 0
    try:
        dest.mkdir()  # exclusive claim: a concurrent installer fails here, before any rollback scope
    except FileExistsError:
        sys.exit(f"{dest} already exists")
    applied = False
    try:
        shutil.copytree(OVERLAY, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)
        _git(a.recipes, "apply", *map(str, PATCHES))
        applied = True
        for rel, needles in GUARDS.items():
            text = (a.recipes / rel).read_text()
            if not all(n in text for n in needles):
                raise RuntimeError(f"{rel}: guard missing after install")
    except Exception as e:
        left = []
        if applied:
            r = _git(a.recipes, "apply", "-R", *map(str, PATCHES), check=False)
            if r.returncode:
                left.append(f"patches not reversed: {r.stderr.strip()}")
        try:
            shutil.rmtree(dest)  # created by the exclusive mkdir above, so it is this run's folder
        except OSError as err:
            left.append(f"{dest} not removed: {err}")
        if left:
            raise RuntimeError(f"install failed ({e}); rollback incomplete, fix by hand: {'; '.join(left)}") from e
        raise
    print(f"installed overlay into {dest}; applied {[p.name for p in PATCHES]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
