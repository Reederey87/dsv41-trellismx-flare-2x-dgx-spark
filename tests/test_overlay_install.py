"""The recipe patch applies to the pinned recipes commit and the installer refuses other commits."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1]
RECIPES = KIT.parents[1] / "hyperflare-recipes"
sys.path.insert(0, str(KIT / "tools"))
import install_overlay

PIN = json.loads((KIT / "recipes" / "inputs.lock.json").read_text())["git"]["hyperflare-recipes"]["commit"]


@pytest.fixture
def pinned_checkout(tmp_path):
    if not (RECIPES / ".git").exists():
        pytest.skip("local hyperflare-recipes clone not present")
    dest = tmp_path / "recipes"
    subprocess.run(["git", "clone", "-q", "--no-checkout", str(RECIPES), str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", PIN], check=True)
    return dest


def _installed_guard(checkout: Path):
    """Compile the installed ``_refuse_npk2_snapshot`` out of the patched trellismx.py and bind it to
    the kit's NPK2 package. (Importing trellismx.py whole needs Flare's ``ignition``; that import is
    re-run on the head in W3-22.)"""
    src = (checkout / "hyperflare_recipes/recipes/deepseek41/trellismx.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_refuse_npk2_snapshot")
    ns = {"__name__": "hyperflare_recipes.recipes.deepseek41.trellismx",
          "__package__": "hyperflare_recipes.recipes.deepseek41", "Path": Path}
    exec(compile(ast.Module([fn], []), "trellismx.py", "exec"), ns)  # noqa: S102 (our own patch text)
    return ns["_refuse_npk2_snapshot"], src


def test_install_on_pinned_commit(pinned_checkout, tmp_path):
    assert install_overlay.main([str(pinned_checkout)]) == 0
    assert (pinned_checkout / "hyperflare_recipes/recipes/deepseek41/npk2/loader.py").is_file()
    guard, src = _installed_guard(pinned_checkout)
    # The guard runs before the world-size early return, so an unsupported TP size cannot skip it.
    body = src[src.index("def resolve_trellismx_source("):]
    assert body.index("_refuse_npk2_snapshot(") < body.index("_SUPPORTED_WORLD_SIZES")
    for marker in ("trellismx_v2_manifest.json", "npk2_lock.json"):
        d = tmp_path / marker.split(".")[0]
        d.mkdir()
        (d / marker).write_text("{}")
        with pytest.raises(ValueError, match="procedural-npk2"):
            guard(d)
    export_root = tmp_path / "export"
    export_root.mkdir()
    (export_root / "manifest.json").write_text('{"codec": "procedural-npk2"}')
    with pytest.raises(ValueError, match="procedural-npk2"):
        guard(export_root)
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "config.json").write_text("{}")
    guard(plain)  # an ordinary base or P8 snapshot passes
    with pytest.raises(SystemExit):  # second install: tree is no longer clean
        install_overlay.main([str(pinned_checkout)])


def test_failed_install_restores_checkout(pinned_checkout, monkeypatch):
    monkeypatch.setattr(install_overlay, "GUARDS", {"hyperflare_recipes/recipes/deepseek41/weights.py": ("nope",)})
    with pytest.raises(RuntimeError, match="guard missing"):
        install_overlay.main([str(pinned_checkout)])
    status = subprocess.run(["git", "-C", str(pinned_checkout), "status", "--porcelain"], capture_output=True,
                            text=True, check=True).stdout
    assert status == ""


def test_rollback_keeps_unrelated_edits(pinned_checkout, monkeypatch):
    """A tracked edit made by someone else during the install survives the rollback."""
    real = install_overlay._git

    def spy(repo, *args, check=True):
        r = real(repo, *args, check=check)
        if args[0] == "apply" and "--check" not in args and "-R" not in args:
            (pinned_checkout / "README.md").write_text("concurrent edit\n")
        return r

    monkeypatch.setattr(install_overlay, "_git", spy)
    monkeypatch.setattr(install_overlay, "GUARDS", {"hyperflare_recipes/recipes/deepseek41/weights.py": ("nope",)})
    with pytest.raises(RuntimeError, match="guard missing"):
        install_overlay.main([str(pinned_checkout)])
    status = subprocess.run(["git", "-C", str(pinned_checkout), "status", "--porcelain"], capture_output=True,
                            text=True, check=True).stdout
    assert status.strip() == "M README.md"
    assert (pinned_checkout / "README.md").read_text() == "concurrent edit\n"


def test_concurrent_install_keeps_the_other_folder(pinned_checkout, monkeypatch):
    """Another installer creates npk2/ after our preflight: we stop without touching it."""
    dest = pinned_checkout / "hyperflare_recipes" / "recipes" / "deepseek41" / "npk2"
    real = install_overlay._git

    def spy(repo, *args, check=True):
        r = real(repo, *args, check=check)
        if args[:2] == ("apply", "--check"):  # last preflight step
            dest.mkdir()
            (dest / "sentinel").write_text("theirs")
        return r

    monkeypatch.setattr(install_overlay, "_git", spy)
    with pytest.raises(SystemExit, match="already exists"):
        install_overlay.main([str(pinned_checkout)])
    assert (dest / "sentinel").read_text() == "theirs"


def test_refuses_incomplete_kit(pinned_checkout, monkeypatch, tmp_path):
    monkeypatch.setattr(install_overlay, "PATCHES", [tmp_path / "missing.patch"])
    with pytest.raises(SystemExit, match="incomplete"):
        install_overlay.main([str(pinned_checkout), "--dry-run"])


def test_refuses_other_commit(pinned_checkout):
    subprocess.run(["git", "-C", str(pinned_checkout), "checkout", "-q", "HEAD~1"], check=True)
    with pytest.raises(SystemExit, match="pinned"):
        install_overlay.main([str(pinned_checkout), "--dry-run"])
