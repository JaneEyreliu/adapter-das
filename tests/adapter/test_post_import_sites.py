# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Every adapter site that patches a sglang class "when it is imported" arms
on a plain ``import`` statement -- the only way launch_server loads modules.

Until 2026-12-03 four sites armed by replacing ``importlib.import_module`` and
waiting for their module to come through it. ``import`` statements resolve
through ``__import__`` and never call it, so on real launches the native-ops
serve gate never armed (L2 on the v1.0.0 tree "passed" with no native op
registered), the model-env backstop and the state-snapshot probe stayed
unarmed, and the layer-dump bridge only worked where sglang's model registry
happened to call ``import_module``.

Each test runs a fresh interpreter: a fake ``sglang`` package on disk, the
adapter from the repo, the site installed, then -- only after
``importlib.import_module`` has been made to raise -- the watched module is
brought in by a plain ``import``. CPU only; no sglang, no GPU.
"""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_ADAPTER_ROOT = str(Path(__file__).resolve().parents[2])

# Keys a site reads or writes; each test starts from the defaults and sets
# what it needs explicitly.
_STRIP_ENV = (
    "HCU_REQUIRE_NATIVE", "HCU_MODEL_ENV", "HCU_DUMP_LAYERS", "HCU_DUMP_INNER",
    "HCU_STATE_SNAPSHOT", "HCU_STATE_SNAPSHOT_PATH", "HCU_STATE_ZERO",
    "SGLANG_DSA_FUSE_TOPK", "SGLANG_NSA_FUSE_TOPK",
    "SGLANG_DISABLE_DSA_INDEXER_FUSION", "SGLANG_MAMBA_CONV_DTYPE",
)

_HEADER = """
    import importlib, os, sys, types

    # An installed adapter's startup hook (.pth) runs even under -I and leaves
    # its own copy pre-imported; every case below must exercise the repo tree.
    for name in [m for m in sys.modules if m == "hcu_adapter" or m.startswith("hcu_adapter.")]:
        del sys.modules[name]

    def forbidden(name, *args, **kwargs):
        raise AssertionError("import_module must not be the arming path: " + name)
"""

# Installed between the site's install() and the import that must trigger it.
_FORBIDDEN = "importlib.import_module = forbidden\n"


def _run(tmp_path, files, site, imports, checks, *, env=None, loaded_first=False):
    """Fresh interpreter. ``site`` installs the hook, ``imports`` brings the
    watched modules in by plain ``import`` statements, ``checks`` asserts.

    ``loaded_first`` flips the order: the modules are in ``sys.modules``
    before the site installs, which must then dispatch at once.
    """
    fake = tmp_path / "fake_sglang"
    for rel, text in files.items():
        path = fake / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
    code = textwrap.dedent(_HEADER) + textwrap.dedent(f"""
        sys.path.insert(0, {str(fake)!r})
        sys.path.insert(0, {_ADAPTER_ROOT!r})
    """)
    if loaded_first:
        code += textwrap.dedent(imports)
    code += textwrap.dedent(site) + _FORBIDDEN
    if not loaded_first:
        code += textwrap.dedent(imports)
    code += textwrap.dedent(checks) + 'print("OK")\n'
    child_env = {k: v for k, v in os.environ.items()
                 if k not in _STRIP_ENV and not k.startswith("PYTHON")}
    # These children install one site by hand; no host bridge is wanted. The
    # gate exports HCU_ADAPTER_HOST=sglang for the whole kernels segment and
    # every child inherited it, paying the full bridge install per process.
    child_env["HCU_ADAPTER_HOST"] = "none"
    child_env.update(env or {})
    out = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", code],
                         capture_output=True, text=True, encoding="utf-8",
                         env=child_env, timeout=180)
    assert out.returncode == 0, "loaded_first=%s\n%s\n%s" % (
        loaded_first, out.stderr, out.stdout)
    assert "OK" in out.stdout


_MODEL_RUNNER = {
    "sglang/__init__.py": "",
    "sglang/srt/__init__.py": "",
    "sglang/srt/model_executor/__init__.py": "",
    "sglang/srt/model_executor/model_runner.py": """
        class ModelRunner:
            def __init__(self, *args, **kwargs):
                self.args = args
    """,
}
_IMPORT_MODEL_RUNNER = "import sglang.srt.model_executor.model_runner as mr\n"


@pytest.mark.parametrize("loaded_first", [False, True])
def test_native_ops_gate_arms_on_a_plain_import(tmp_path, loaded_first):
    # The verdict the v1.0.0 L2 run never got: no native op registered in
    # the process -> the launch is refused instead of serving on ninja JIT.
    _run(
        tmp_path, _MODEL_RUNNER,
        site="""
            native = types.ModuleType("sgl_kernel._native")
            native.native_available = lambda: False
            sys.modules["sgl_kernel"] = types.ModuleType("sgl_kernel")
            sys.modules["sgl_kernel._native"] = native
            from hcu_adapter.bridges import sglang_native_ops_gate as gate
            gate.install()
        """,
        imports=_IMPORT_MODEL_RUNNER,
        checks="""
            assert mr.ModelRunner._hcu_native_ops_gated is True
            try:
                mr.ModelRunner()
            except RuntimeError as e:
                assert "native sgl_kernel ops" in str(e), e
            else:
                raise AssertionError("launch without native ops was not refused")
        """,
        loaded_first=loaded_first,
    )


@pytest.mark.parametrize("loaded_first", [False, True])
def test_model_env_backstop_arms_on_a_plain_import(tmp_path, loaded_first):
    # API-style launch: nothing in argv to sniff, so only the backstop can
    # derive the defaults from the config handed to ModelRunner.
    _run(
        tmp_path, _MODEL_RUNNER,
        site="""
            from hcu_adapter.infra import model_env
            model_env.install()
        """,
        imports=_IMPORT_MODEL_RUNNER,
        checks="""
            assert mr.ModelRunner._hcu_model_env_patched is True
            mr.ModelRunner(types.SimpleNamespace(index_kpool=1))
            assert os.environ["SGLANG_DSA_FUSE_TOPK"] == "0"
            assert os.environ["SGLANG_DISABLE_DSA_INDEXER_FUSION"] == "1"
        """,
        loaded_first=loaded_first,
    )


_SNAPSHOT = {
    "sglang/__init__.py": "",
    "sglang/srt/__init__.py": "",
    "sglang/srt/mem_cache/__init__.py": "",
    "sglang/srt/mem_cache/memory_pool.py": """
        class MambaPool:
            def clear_slots(self, indices):
                return "cleared"
    """,
    "sglang/srt/models/__init__.py": "",
    "sglang/srt/models/glm5_next.py": """
        class Glm5NextModel:
            def forward(self, batch):
                return "fwd"
    """,
}
_IMPORT_SNAPSHOT_TARGETS = """
    import sglang.srt.mem_cache.memory_pool as pool
    import sglang.srt.models.glm5_next as model
"""


@pytest.mark.parametrize("loaded_first", [False, True])
def test_state_snapshot_arms_on_a_plain_import(tmp_path, loaded_first):
    # Both watched modules: the pool's clear witness and the model forward.
    _run(
        tmp_path, _SNAPSHOT,
        site="""
            from hcu_adapter.infra import state_snapshot
            state_snapshot.install()
        """,
        imports=_IMPORT_SNAPSHOT_TARGETS,
        checks="""
            assert model._hcu_state_snap_patched is True
            assert model.Glm5NextModel().forward(None) == "fwd"
            assert pool.MambaPool().clear_slots([]) == "cleared"
            with open(os.environ["HCU_STATE_SNAPSHOT_PATH"]) as f:
                records = f.read().splitlines()
            assert len(records) == 1 and '"clear_witness"' in records[0], records
        """,
        env={"HCU_STATE_SNAPSHOT_PATH": str(tmp_path / "snap.jsonl")},
        loaded_first=loaded_first,
    )


_DUMP = {
    "sglang/__init__.py": "",
    "sglang/srt/__init__.py": "",
    "sglang/srt/models/__init__.py": "",
    "sglang/srt/models/glm4_moe.py": """
        class GlmMoeDsaForCausalLM:
            def __init__(self):
                self.model = None
    """,
    "sglang/srt/models/glm5_next.py": """
        class Glm5NextForCausalLM:
            def __init__(self):
                self.model = None
    """,
}
_IMPORT_DUMP_TARGETS = """
    import sglang.srt.models.glm4_moe as g4
    import sglang.srt.models.glm5_next as g5
"""


@pytest.mark.parametrize("loaded_first", [False, True])
def test_layer_dump_arms_on_a_plain_import(tmp_path, loaded_first):
    # glm5_next arrives through a plain `import` inside glm5_next_nextn.py
    # when the draft model loads first; both targets must be patched.
    _run(
        tmp_path, _DUMP,
        site="""
            from hcu_adapter.bridges import sglang_layer_dump
            sglang_layer_dump.install()
        """,
        imports=_IMPORT_DUMP_TARGETS,
        checks="""
            assert g4._hcu_dump_patched is True, "glm4_moe not patched"
            assert g5._hcu_dump_patched is True, "glm5_next not patched"
            assert g4.GlmMoeDsaForCausalLM().model is None  # wrapped init still builds
            assert g5.Glm5NextForCausalLM().model is None
        """,
        env={"HCU_DUMP_LAYERS": "1"},
        loaded_first=loaded_first,
    )
