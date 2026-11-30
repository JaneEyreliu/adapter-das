# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Multi-host bootstrap selection contracts.

Run: python3 -m pytest -q tests/adapter/test_bootstrap.py
"""

from __future__ import annotations

import logging
import pytest
import json
import os
from pathlib import Path
import subprocess
import sys

import hcu_adapter.infra.bootstrap as bootstrap
from hcu_adapter.infra.bootstrap import (
    ACTIVE_HOST_ENV,
    detect_host,
    propagate_host,
)


def _detect(
    *,
    argv=(),
    loaded=(),
    orig_argv=(),
    public="auto",
    inherited=None,
):
    environment = {"HCU_ADAPTER_HOST": public}
    if inherited is not None:
        environment[ACTIVE_HOST_ENV] = inherited
    return detect_host(
        argv=argv,
        loaded_modules=loaded,
        environment=environment,
        orig_argv=orig_argv,
    )


@pytest.mark.parametrize("host", ["sglang", "vllm", "deepinfer"])
def test_explicit_host_overrides_inherited_selection(host):
    other = "vllm" if host == "sglang" else "sglang"

    assert _detect(public=host, inherited=other) == host


def test_explicit_none_disables_an_inherited_host():
    assert _detect(public="none", inherited="sglang") is None


def test_invalid_explicit_host_is_rejected():
    with pytest.raises(ValueError, match="HCU_ADAPTER_HOST"):
        _detect(public="invalid-host")


@pytest.mark.parametrize("host", ["sglang", "vllm", "deepinfer"])
def test_inherited_automatic_host_survives_generic_child_argv(host):
    assert _detect(
        argv=("-c", "from multiprocessing.spawn import spawn_main;spawn_main()"),
        orig_argv=("python", "-c", "from multiprocessing.spawn import spawn_main;spawn_main()"),
        inherited=host,
    ) == host


# What sitecustomize sees for a real launch. With ``-m`` sys.argv[0] is the
# bare flag and only sys.orig_argv names the module; runpy replaces that first
# element with the module file afterwards (the second shape below, for an
# install() called from inside the module). A console script is sys.argv[0],
# and sys.orig_argv repeats it after the interpreter.
_SITE = "/usr/local/lib/python3.12/site-packages"
_PY = "/usr/local/bin/python3"


@pytest.mark.parametrize(
    ("argv", "orig_argv", "expected"),
    [
        (
            ("-m", "--port", "30000"),
            ("python3", "-m", "sglang.launch_server", "--port", "30000"),
            "sglang",
        ),
        (
            (f"{_SITE}/sglang/launch_server.py", "--port", "30000"),
            ("python3", "-m", "sglang.launch_server", "--port", "30000"),
            "sglang",
        ),
        (
            ("-m", "--model", "/m"),
            ("python", "-m", "vllm.entrypoints.openai.api_server", "--model", "/m"),
            "vllm",
        ),
        (
            ("-m", "--model", "/m"),
            ("python", "-m", "deepinfer.entrypoints.openai.api_server", "--model", "/m"),
            "deepinfer",
        ),
        (
            ("-m", "--port", "30000"),
            ("python3", "-B", "-m", "sglang.launch_server", "--port", "30000"),
            "sglang",
        ),
        (
            ("-m",),
            ("python3", "-Xutf8", "-Wignore", "-m", "sglang.launch_server"),
            "sglang",
        ),
        (
            ("-m",),
            ("python3", "-X", "utf8", "-W", "ignore", "-Q", "off", "-m", "sglang.launch_server"),
            "sglang",
        ),
        (
            ("/usr/local/bin/sglang", "serve", "/model"),
            (_PY, "/usr/local/bin/sglang", "serve", "/model"),
            "sglang",
        ),
        (
            ("/usr/local/bin/vllm", "serve", "/model"),
            (_PY, "/usr/local/bin/vllm", "serve", "/model"),
            "vllm",
        ),
        (
            ("/usr/local/bin/deepinfer", "serve", "/model"),
            (_PY, "/usr/local/bin/deepinfer", "serve", "/model"),
            "deepinfer",
        ),
        (("sglang", "serve", "/model"), ("sglang", "serve", "/model"), "sglang"),
        (("sglang.serve",), ("sglang.serve",), "sglang"),
        (
            ("C:\\Scripts\\vllm.exe", "serve", "/model"),
            ("C:\\Scripts\\vllm.exe", "serve", "/model"),
            "vllm",
        ),
    ],
)
def test_launch_intent_selects_exactly_one_host(argv, orig_argv, expected):
    assert _detect(argv=argv, orig_argv=orig_argv) == expected


@pytest.mark.parametrize(
    ("argv", "orig_argv"),
    [
        # the sglang plugin's own launcher and console script run sglang's server
        (
            ("-m", "--model-path", "/m", "--port", "30001"),
            ("python3", "-m", "hcu_sglang", "--model-path", "/m", "--port", "30001"),
        ),
        (
            (f"{_SITE}/hcu_sglang/__main__.py", "--model-path", "/m", "--port", "30001"),
            ("python3", "-m", "hcu_sglang", "--model-path", "/m", "--port", "30001"),
        ),
        (
            ("/usr/local/bin/hcu-sglang-serve", "--model-path", "/m"),
            (_PY, "/usr/local/bin/hcu-sglang-serve", "--model-path", "/m"),
        ),
    ],
)
def test_sglang_plugin_launcher_selects_sglang(argv, orig_argv):
    assert _detect(argv=argv, orig_argv=orig_argv) == "sglang"


@pytest.mark.parametrize(
    ("argv", "orig_argv"),
    [
        # the router's server launcher imports sglang itself and spawns servers
        (
            ("-m", "--prefill", "1", "--decode", "1"),
            ("python3", "-m", "sglang_router.launch_server", "--prefill", "1", "--decode", "1"),
        ),
        (
            ("/usr/local/bin/sglang-router", "launch-server", "--prefill", "1"),
            (_PY, "/usr/local/bin/sglang-router", "launch-server", "--prefill", "1"),
        ),
    ],
)
def test_sglang_router_selects_sglang(argv, orig_argv):
    assert _detect(argv=argv, orig_argv=orig_argv) == "sglang"


@pytest.mark.parametrize(
    ("argv", "orig_argv"),
    [
        # a bare interpreter, a REPL
        (("",), ("python",)),
        # pip and pytest see the same packages as a server
        (("/usr/local/bin/pip", "list"), (_PY, "/usr/local/bin/pip", "list")),
        (("-m", "install", "x"), ("python3", "-m", "pip", "install", "x")),
        (("-m", "-q", "tests/"), ("python3", "-m", "pytest", "-q", "tests/")),
        (("/usr/local/bin/pytest", "-q"), (_PY, "/usr/local/bin/pytest", "-q")),
        # a script that merely mentions a host in its arguments or its path
        (
            ("serve.py", "--served-model-name", "vllm.demo"),
            ("python", "serve.py", "--served-model-name", "vllm.demo"),
        ),
        (
            ("/opt/sglang/serve.py", "--model", "/m"),
            ("python3", "/opt/sglang/serve.py", "--model", "/m"),
        ),
        # ``-m`` among the program's own options is not a launch
        (
            (f"{_SITE}/pytest/__main__.py", "-m", "sglang.launch_server", "tests/"),
            ("python3", "-m", "pytest", "-m", "sglang.launch_server", "tests/"),
        ),
        (
            ("tool.py", "-m", "sglang.bench_one_batch"),
            ("python", "tool.py", "-m", "sglang.bench_one_batch"),
        ),
        # inline code and stdin scripts carry no launch
        (("-c", "import sglang"), ("python", "-c", "import sglang")),
        (("-c", "-1"), ("python", "-c", "-1")),
        (("-",), ("python", "-")),
        # a module whose name merely starts like a host
        (("-m", "--model", "/m"), ("python3", "-m", "sglang_bench", "--model", "/m")),
    ],
)
def test_process_without_a_launch_clue_selects_no_host(argv, orig_argv):
    assert _detect(argv=argv, orig_argv=orig_argv) is None
    assert bootstrap._detect_host(
        argv, (), {"HCU_ADAPTER_HOST": "auto"}, orig_argv
    ) == (None, "no-launch-clue")


@pytest.mark.parametrize("module_name", ["sglang", "sglang.srt.server"])
def test_loaded_sglang_module_selects_sglang(module_name):
    assert _detect(loaded=(module_name,)) == "sglang"


@pytest.mark.parametrize("module_name", ["vllm", "vllm.engine.arg_utils"])
def test_loaded_vllm_module_selects_vllm(module_name):
    assert _detect(loaded=(module_name,)) == "vllm"


@pytest.mark.parametrize("module_name", ["deepinfer", "deepinfer.engine.llm_engine"])
def test_loaded_deepinfer_module_selects_deepinfer(module_name):
    assert _detect(loaded=(module_name,)) == "deepinfer"


@pytest.mark.parametrize("host", ["sglang", "vllm", "none"])
def test_selected_host_is_propagated_without_overwriting_public_choice(host):
    environment = {"HCU_ADAPTER_HOST": "auto"}

    propagate_host(host, environment)

    assert environment == {
        "HCU_ADAPTER_HOST": "auto",
        ACTIVE_HOST_ENV: host,
    }


class _Bridge:
    def __init__(self, event, events, failure=None):
        self.event = event
        self.events = events
        self.failure = failure

    def install(self):
        self.events.append(self.event)
        if self.failure is not None:
            raise self.failure


def _arm_install(monkeypatch, *, hip=True, host="sglang", common_failure=None, launch=True):
    events = []
    modules = {
        "hcu_adapter.bridges.common": _Bridge(
            "common", events, failure=common_failure
        ),
        "hcu_adapter.bridges.sglang": _Bridge("sglang", events),
        "hcu_adapter.bridges.vllm": _Bridge("vllm", events),
        "hcu_adapter.bridges.deepinfer": _Bridge("deepinfer", events),
    }
    monkeypatch.setattr(bootstrap, "_is_hip", lambda: hip)
    monkeypatch.setattr(bootstrap, "_loaded_module_names", lambda: ())
    monkeypatch.setattr(
        bootstrap.importlib,
        "import_module",
        lambda name: modules[name],
    )
    monkeypatch.setattr(bootstrap, "_installed_pid", None)
    monkeypatch.delenv(ACTIVE_HOST_ENV, raising=False)
    monkeypatch.setenv("HCU_ADAPTER_HOST", "auto")
    # pytest's own command line launches no host; stand in for the process
    # under test, in the shape sitecustomize sees: a server launch, or pytest
    # itself when ``launch`` is off.
    if launch:
        monkeypatch.setattr(bootstrap.sys, "argv", ["-m", "--port", "30000"])
        monkeypatch.setattr(
            bootstrap.sys, "orig_argv",
            ["python3", "-m", f"{host}.launch_server", "--port", "30000"],
        )
    else:
        monkeypatch.setattr(bootstrap.sys, "argv", ["-m", "-q"])
        monkeypatch.setattr(
            bootstrap.sys, "orig_argv", ["python3", "-m", "pytest", "-q"]
        )
    return events


@pytest.mark.parametrize("host", ["sglang", "vllm"])
def test_install_runs_common_before_the_selected_host(monkeypatch, caplog, host):
    events = _arm_install(monkeypatch, host=host)

    bootstrap.install()

    assert events == ["common", host]
    assert f"host={host} source=argv" in caplog.text


def test_deepinfer_installs_without_the_early_common_bridge(monkeypatch, caplog):
    events = _arm_install(monkeypatch, host="deepinfer")

    bootstrap.install()

    assert events == ["deepinfer"]
    assert "host=deepinfer source=argv" in caplog.text


@pytest.mark.parametrize("hip", [True, False])
def test_invalid_explicit_host_warns_only_on_hip(monkeypatch, caplog, hip):
    events = _arm_install(monkeypatch, hip=hip)
    monkeypatch.setenv("HCU_ADAPTER_HOST", "invalid-host")

    with caplog.at_level(logging.WARNING, logger="hcu.adapter"):
        bootstrap.install()

    assert events == []
    assert ("HCU adapter bootstrap disabled" in caplog.text) is hip


def test_install_is_process_idempotent(monkeypatch):
    events = _arm_install(monkeypatch)

    bootstrap.install()
    bootstrap.install()

    assert events == ["common", "sglang"]


def test_common_failure_does_not_block_the_selected_host(monkeypatch):
    events = _arm_install(monkeypatch, common_failure=RuntimeError("guard failed"))

    bootstrap.install()

    assert events == ["common", "sglang"]


@pytest.mark.parametrize("launcher", ["/usr/local/bin/ninja", "ninja.exe"])
def test_ninja_cli_skips_bootstrap_before_hip_probe(monkeypatch, launcher):
    events = _arm_install(monkeypatch)
    monkeypatch.setenv(ACTIVE_HOST_ENV, "sglang")
    monkeypatch.setattr(bootstrap.sys, "argv", [launcher, "-v"])

    def unexpected_hip_probe():
        pytest.fail("Ninja CLI must not probe HIP or import adapter bridges")

    monkeypatch.setattr(bootstrap, "_is_hip", unexpected_hip_probe)
    bootstrap.install()

    assert events == []
    assert bootstrap._installed_pid == bootstrap.os.getpid()


def test_worker_with_ninja_argument_still_installs(monkeypatch):
    events = _arm_install(monkeypatch)
    monkeypatch.setenv(ACTIVE_HOST_ENV, "sglang")
    monkeypatch.setattr(bootstrap.sys, "argv", ["-c", "/usr/local/bin/ninja"])
    monkeypatch.setattr(
        bootstrap.sys, "orig_argv",
        ["python", "-c", "from multiprocessing.spawn import spawn_main; spawn_main()"],
    )

    bootstrap.install()

    assert events == ["common", "sglang"]


def test_install_is_a_noop_on_non_hip(monkeypatch):
    events = _arm_install(monkeypatch, hip=False)

    bootstrap.install()

    assert events == []
    assert ACTIVE_HOST_ENV not in bootstrap.os.environ


def test_process_without_a_launch_clue_is_left_as_if_unadapted(monkeypatch, caplog):
    events = _arm_install(monkeypatch, launch=False)

    def unexpected_hip_probe():
        pytest.fail("a process that launches no host must not import torch or a bridge")

    monkeypatch.setattr(bootstrap, "_is_hip", unexpected_hip_probe)
    with caplog.at_level(logging.WARNING, logger="hcu.adapter"):
        bootstrap.install()

    assert events == []
    assert ACTIVE_HOST_ENV not in bootstrap.os.environ
    assert bootstrap._installed_pid == bootstrap.os.getpid()
    assert [record for record in caplog.records if record.name == "hcu.adapter"] == []


@pytest.mark.parametrize("host", ["sglang", "vllm", "deepinfer"])
def test_scheduler_device_selection_precedes_gpu_initializing_bridges(monkeypatch, host):
    from hcu_adapter.bridges import sglang_spawn_device

    events = _arm_install(monkeypatch, host=host)
    monkeypatch.setattr(sglang_spawn_device, "select_inherited_device",
                        lambda: events.append("select-device"))
    bootstrap.install()
    expected = ["select-device", "common", host] if host == "sglang" else (
        [host] if host == "deepinfer" else ["common", host])
    assert events == expected


def test_device_selection_failure_does_not_enter_gpu_initializing_bridges(monkeypatch):
    from hcu_adapter.bridges import sglang_spawn_device

    events = _arm_install(monkeypatch)
    def fail():
        raise RuntimeError("assigned device unavailable")
    monkeypatch.setattr(sglang_spawn_device, "select_inherited_device", fail)
    with pytest.raises(RuntimeError, match="assigned device unavailable"):
        bootstrap.install()
    assert events == []


@pytest.mark.parametrize("original", [None, "0", "1"])
@pytest.mark.parametrize("fails", [False, True])
def test_bootstrap_restores_import_env_even_after_host_failure(monkeypatch, original, fails):
    events = _arm_install(monkeypatch, host="vllm")
    key = "PYTORCH_NVML_BASED_CUDA_CHECK"
    if original is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, original)
    import_module = bootstrap.importlib.import_module

    def install_host():
        # vLLM env_override unconditionally writes 1, including over explicit 0.
        bootstrap.os.environ[key] = "1"
        if fails:
            raise RuntimeError("host import failed after env_override")

    host_bridge = type("HostBridge", (), {"install": staticmethod(install_host)})
    monkeypatch.setattr(
        bootstrap.importlib, "import_module",
        lambda name: host_bridge if name == "hcu_adapter.bridges.vllm"
        else import_module(name),
    )
    bootstrap.install()
    assert bootstrap.os.environ.get(key) == original
    assert events == ["common"]

@pytest.mark.parametrize("host", ["sglang", "vllm", "deepinfer"])
def test_stdlib_resource_tracker_entry_does_not_load_gpu_runtime(tmp_path, host):
    root = Path(__file__).resolve().parents[2]
    startup = tmp_path / "sitecustomize.py"
    startup.write_text(
        "import json, sys\n"
        "from hcu_adapter.infra.bootstrap import install\n"
        "install()\n"
        "print(json.dumps({'gpu_modules': sorted(name for name in sys.modules "
        "if name.split('.')[0] in {'torch', 'aiter', 'sglang', 'vllm', 'deepinfer'})}))\n"
    )
    environment = dict(os.environ, HCU_ADAPTER_HOST=host, HIP_VISIBLE_DEVICES="",
                       PYTHONPATH=os.pathsep.join([str(tmp_path), str(root)]))
    result = subprocess.run(
        [sys.executable, "-B", "-c", "from multiprocessing.resource_tracker import main;main(0)"],
        input="", capture_output=True, text=True, env=environment, timeout=45,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"gpu_modules": []}


@pytest.mark.parametrize("code", [
    "from multiprocessing.spawn import spawn_main;spawn_main()",
    "from multiprocessing.resource_tracker import main;main(0);run_model()",
    "print('from multiprocessing.resource_tracker import main;main(0)')",
    "from multiprocessing.resource_tracker import main;main(-1)",
])
def test_only_the_exact_stdlib_helper_can_bypass_bootstrap(monkeypatch, code):
    events = _arm_install(monkeypatch)
    monkeypatch.setenv("HCU_ADAPTER_HOST", "sglang")
    monkeypatch.setattr(bootstrap.sys, "argv", ["-c"])
    monkeypatch.setattr(bootstrap.sys, "orig_argv", ["python", "-c", code])
    bootstrap.install()
    assert events == ["common", "sglang"]


def test_resource_tracker_returns_before_hardware_detection(monkeypatch):
    events = _arm_install(monkeypatch)
    monkeypatch.setattr(bootstrap.sys, "argv", ["-c"])
    monkeypatch.setattr(bootstrap.sys, "orig_argv", [
        "python", "-B", "-c", "from multiprocessing.resource_tracker import main;main(19)",
    ])
    def reject_runtime():
        raise AssertionError("stdlib tracking helper touched the GPU runtime")
    monkeypatch.setattr(bootstrap, "_is_hip", reject_runtime)
    bootstrap.install()
    bootstrap.install()
    assert events == []


def test_model_cli_arguments_cannot_be_mistaken_for_interpreter_code(monkeypatch):
    events = _arm_install(monkeypatch)
    helper = "from multiprocessing.resource_tracker import main;main(19)"
    monkeypatch.setenv("HCU_ADAPTER_HOST", "sglang")
    monkeypatch.setattr(bootstrap.sys, "orig_argv", ["python", "service.py", "-c", helper])
    monkeypatch.setattr(bootstrap.sys, "argv", ["service.py", "-c", helper])
    bootstrap.install()
    assert events == ["common", "sglang"]


# A real interpreter, started the way the launchers start it. The probe stands in
# for a HIP interpreter and for the bridge chain, so the selection is observable
# on any machine; what is under test is the command line the interpreter hands
# to sitecustomize (under ``-m`` ``sys.argv[0]`` is the bare flag: the module is
# only named in ``sys.orig_argv``).
_LAUNCH_PROBE = """
import sys, types
import hcu_adapter.infra.bootstrap as bootstrap
sys.modules["torch"] = types.SimpleNamespace(version=types.SimpleNamespace(hip="1"))
sys.modules["hcu_adapter.bridges.sglang_spawn_device"] = types.SimpleNamespace(
    select_inherited_device=lambda: None)
bootstrap.importlib.import_module = lambda name: types.SimpleNamespace(install=lambda: None)
bootstrap.install()
"""


def _child_environment(tmp_path):
    root = Path(__file__).resolve().parents[2]
    environment = {
        key: value for key, value in os.environ.items()
        if not key.startswith(("HCU_", "_HCU_"))
    }
    environment.update(
        HCU_ADAPTER_HOST="auto",
        PYTHONPATH=os.pathsep.join([str(tmp_path), str(root)]),
    )
    return environment


def _run_child(tmp_path, arguments):
    result = subprocess.run(
        [sys.executable, "-B", *arguments],
        capture_output=True, text=True, env=_child_environment(tmp_path),
        cwd=tmp_path, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return [
        line.split("HCU adapter")[-1]
        for line in result.stderr.splitlines() if "HCU adapter" in line
    ], result.stdout


@pytest.mark.parametrize(
    ("arguments", "host"),
    [
        (["-c", "pass"], None),
        (["-m", "pip", "--version"], None),
        (["-m", "sglang.launch_server"], "sglang"),
        (["-m", "hcu_sglang"], "sglang"),
    ],
)
def test_real_interpreter_launch_forms(tmp_path, arguments, host):
    (tmp_path / "sitecustomize.py").write_text(_LAUNCH_PROBE)
    for package, script in (("sglang", "launch_server.py"), ("hcu_sglang", "__main__.py")):
        (tmp_path / package).mkdir()
        (tmp_path / package / "__init__.py").write_text("")
        (tmp_path / package / script).write_text(
            "import os\nprint('HOST', os.environ.get('_HCU_ADAPTER_ACTIVE_HOST'))\n"
        )

    adapter_lines, stdout = _run_child(tmp_path, arguments)

    if host is None:
        assert adapter_lines == []
    else:
        assert adapter_lines == [f" bootstrap: host={host} source=argv"]
        assert f"HOST {host}" in stdout


def test_plain_interpreter_is_left_as_if_unadapted(tmp_path):
    """The user-facing contract: ``python`` or ``pip`` on an installed image
    prints nothing from the adapter and loads no torch."""
    (tmp_path / "sitecustomize.py").write_text(
        "from hcu_adapter.infra.bootstrap import install\ninstall()\n"
    )

    adapter_lines, stdout = _run_child(
        tmp_path, ["-c", "import sys; print('torch' in sys.modules)"]
    )

    assert adapter_lines == []
    assert stdout.strip() == "False"

