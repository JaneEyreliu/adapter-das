# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""L0 门禁和 tier-matrix 生成器读的必须是检出的这棵树，不是镜像里预装的旧包。

镜像预装的 hcu-adapter 自带 sitecustomize.py，解释器一启动就把 site-packages 的
``hcu_adapter`` import 进 sys.modules。``ci/l0_gate.py`` 的 registry-ops、tier-matrix
两项靠 import 取 ``BACKEND_CATALOG``，缓存不清就会拿旧目录作答：2026-12-23 nightly
（run 51162313156）在一棵自洽的树上把 #312 的新算子判成"未登记"、tier-matrix 判成"过期"。

本文件用「旧包 + sitecustomize」复现那个环境，按 CI 的调用方式跑两个真实入口：
``ci/l0_gate.py`` 和 ``tools/gen_tier_matrix.py --check``。入口都在独立解释器里跑：
启动时的 sitecustomize 只在进程启动那一刻生效，在 pytest 自己的进程里清
``sys.modules`` 会拆掉别的用例已经拿到的模块对象。

Run: pytest -q tests/adapter/test_l0_gate_source_tree.py
"""

import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]

# The previous wheel: the same sitecustomize the real package ships, around a
# catalog that knows none of the checkout's ops.
_STALE_SITE = {
    "sitecustomize.py": "from hcu_adapter.infra.bootstrap import install\n\ninstall()\n",
    "hcu_adapter/__init__.py": "",
    "hcu_adapter/infra/__init__.py": "",
    "hcu_adapter/infra/bootstrap.py": "def install():\n    pass\n",
    "hcu_adapter/infra/hcu_config.py": "BACKEND_CATALOG = {}\n",
}

# What the probe child prints: where its hcu_adapter came from.
_WHICH_ADAPTER = "import hcu_adapter; print(hcu_adapter.__file__)"


def _image_with_stale_wheel(tmp_path):
    """The CI image as far as a Python child can tell: env whose startup loads the old package."""
    site = tmp_path / "site"
    for name, text in _STALE_SITE.items():
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    env = {**os.environ, "PYTHONPATH": str(site), "HCU_ADAPTER_HOST": "none"}
    # The pit is really there: this interpreter starts with the stale package loaded.
    probe = _run([sys.executable, "-c", _WHICH_ADAPTER], env)
    assert Path(probe.stdout.strip()).resolve().is_relative_to(site.resolve())
    return env


def _run(args, env, timeout=120):
    result = subprocess.run(args, cwd=_ROOT, env=env, text=True, capture_output=True, timeout=timeout)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def test_gate_judges_the_checkout_in_the_ci_image(tmp_path):
    env = _image_with_stale_wheel(tmp_path)
    # The nightly's own call.
    gate = _run([sys.executable, str(_ROOT / "ci" / "l0_gate.py")], env, timeout=600)
    assert "l0 gate: GREEN" in gate.stdout


def test_tier_matrix_check_judges_the_checkout_in_the_ci_image(tmp_path):
    env = _image_with_stale_wheel(tmp_path)
    _run([sys.executable, str(_ROOT / "tools" / "gen_tier_matrix.py"), "--check"], env)
