# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""``post_import.on_module_loaded`` fires for every way a module can load.

The helper replaces the ``importlib.import_module`` swap that three adapter
sites used and that never saw a plain ``import`` statement. These tests
drive it in fresh interpreters against a throwaway package on disk, with
``importlib.import_module`` forbidden after the watch is registered, so no
test can pass through the old path by accident. CPU only.
"""
import ast
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from hcu_adapter.infra import post_import

_ADAPTER_ROOT = str(Path(__file__).resolve().parents[2])


@pytest.fixture(autouse=True)
def _clean():
    post_import.reset()
    yield
    post_import.reset()


@pytest.fixture
def pkg(tmp_path):
    """A package whose ``app`` module imports ``target`` by a plain statement."""
    root = tmp_path / "pi_pkg"
    root.mkdir()
    (root / "__init__.py").write_text("", encoding="utf-8")
    (root / "target.py").write_text(
        "class Runner:\n    def __init__(self):\n        self.ready = True\n",
        encoding="utf-8")
    (root / "app.py").write_text(
        "from pi_pkg import target\n\n\ndef make():\n    return target.Runner()\n",
        encoding="utf-8")
    return root


def _fresh(root, body, poison_import_module=True):
    """Run ``body`` in a fresh isolated interpreter. ``-I`` drops PYTHONPATH
    and cwd, so the adapter root and the package's parent directory are added by hand."""
    poison = textwrap.dedent("""
        importlib.import_module = lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("import_module must not be the arming path"))
    """) if poison_import_module else ""
    code = textwrap.dedent(f"""
        import importlib, sys
        sys.path.insert(0, {_ADAPTER_ROOT!r})
        sys.path.insert(0, {str(root.parent)!r})   # the PARENT: `import pi_pkg` must find the package
        from hcu_adapter.infra import post_import
    """) + textwrap.dedent(body) + poison
    out = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", code],
                         capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0, out.stderr
    assert "OK" in out.stdout
    return out


def test_fires_for_a_plain_import_statement(pkg):
    # The case the old pattern missed: upstream loads the module with `import`,
    # here transitively through another module of the same package.
    _fresh(pkg, """
        seen = []
        post_import.on_module_loaded("pi_pkg.target", seen.append)
        import pi_pkg.app
        assert seen == [sys.modules["pi_pkg.target"]], seen
        assert pi_pkg.app.make().ready
        print("OK")
    """)


def test_callback_runs_after_module_body_and_before_importer_continues(pkg):
    # The importer must get a fully built module, and the callback must have
    # run before the importing module's own body continues.
    _fresh(pkg, """
        def wrap(m):
            assert m.Runner.__init__.__doc__ is None
            m.wrapped = True
        post_import.on_module_loaded("pi_pkg.target", wrap)
        import pi_pkg.app
        assert pi_pkg.app.target.wrapped is True
        print("OK")
    """)


def test_already_loaded_module_dispatches_immediately(pkg):
    # Loaded BEFORE the watch: the callback still runs, synchronously, once.
    _fresh(pkg, """
        import pi_pkg.target
        seen = []
        post_import.on_module_loaded("pi_pkg.target", seen.append)
        assert len(seen) == 1 and seen[0] is sys.modules["pi_pkg.target"]
        post_import.on_module_loaded("pi_pkg.target", seen.append)
        assert len(seen) == 2
        print("OK")
    """)


def test_import_module_path_still_works(pkg):
    # Not the arming path any more, but a caller that uses it must keep working.
    _fresh(pkg, """
        seen = []
        post_import.on_module_loaded("pi_pkg.target", seen.append)
        mod = importlib.import_module("pi_pkg.target")
        assert len(seen) == 1 and seen[0] is mod
        print("OK")
    """, poison_import_module=False)


def test_failing_callback_does_not_break_the_import(pkg):
    # A broken post-import hook must never turn a healthy import into an
    # error; the module still loads and the next callback still runs.
    _fresh(pkg, """
        ok = []
        post_import.on_module_loaded("pi_pkg.target", lambda m: 1 / 0)
        post_import.on_module_loaded("pi_pkg.target", ok.append)
        import pi_pkg.target
        assert len(ok) == 1 and pi_pkg.target.Runner().ready
        print("OK")
    """)


def test_module_initialising_when_watched_is_left_to_the_finder(pkg):
    # A module caught mid-initialisation (circular import) is not "loaded":
    # dispatching then would hand the callback a half-built module.
    _fresh(pkg, """
        import pi_pkg.target as t
        t.__spec__._initializing = True
        seen = []
        post_import.on_module_loaded("pi_pkg.target", seen.append)
        assert seen == [], "must not dispatch a half-initialised module"
        assert "pi_pkg.target" in post_import._PENDING
        print("OK")
    """)


def test_reset_removes_the_finder_and_pending_watches():
    post_import.on_module_loaded("never.loaded_module_x", lambda m: None)
    assert post_import._FINDER in sys.meta_path
    post_import.reset()
    assert post_import._FINDER is None
    assert post_import._FINDER not in sys.meta_path
    assert post_import._PENDING == {}


def test_the_adapter_package_no_longer_swaps_import_module():
    # The pattern this helper replaced must not come back: a site that waits
    # for its module to come through importlib.import_module never sees a
    # plain `import`. Watch the import through on_module_loaded instead.
    package = Path(_ADAPTER_ROOT) / "hcu_adapter"
    offenders = []
    for path in sorted(package.rglob("*.py")):
        tree = ast.parse(path.read_bytes(), str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                targets = [node.target]
            else:
                targets = []
            swapped = any(
                isinstance(t, ast.Attribute) and t.attr == "import_module"
                for t in targets
            )
            if (
                isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "setattr" and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "import_module"
            ):
                swapped = True
            if swapped:
                offenders.append(
                    "%s:%d" % (path.relative_to(package.parent).as_posix(), node.lineno)
                )
    assert not offenders, (
        "importlib.import_module swapped at:\n  " + "\n  ".join(offenders)
        + "\nA hook armed this way never fires for a plain `import` statement;"
        " use hcu_adapter.infra.post_import.on_module_loaded."
    )
