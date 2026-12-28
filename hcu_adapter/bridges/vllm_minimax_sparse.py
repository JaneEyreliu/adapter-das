# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Preserve Core M3 sparse decode math with a bounded HCU launch stage."""
import ast
import hashlib
import importlib.abc
import importlib.machinery
import inspect
import json
import sys
from hcu_adapter.infra.kill_switch import op_disabled

TARGET='vllm.models.minimax_m3.common.ops.sparse_attn'
OP='vllm_minimax_m3_sparse_decode'
EXPECTED_SOURCE='52fbd8e4b6fa893f2102d2657184f1501630da25e3abe62363405ee9b786a5c7'


def source_fingerprint(function):
    """Canonical AST independent of CPython dump formatting and empty generics."""
    def canonical(node):
        if isinstance(node, ast.AST):
            fields = {}
            for name, value in ast.iter_fields(node):
                # Added in Python 3.12. Nonempty generics remain part of identity.
                if name == "type_params" and not value:
                    continue
                fields[name] = canonical(value)
            return [type(node).__name__, fields]
        if isinstance(node, list):
            return [canonical(value) for value in node]
        return node
    payload = json.dumps(canonical(function), sort_keys=True,
                         separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode()).hexdigest()


class OneStageKernel:
    def __init__(self, kernel):
        self.kernel=kernel

    def __getattr__(self,name):
        return getattr(self.kernel,name)

    def __getitem__(self,grid):
        launch=self.kernel[grid]
        def run(*args,**kwargs):
            if op_disabled(OP):
                raise RuntimeError('M3 HCU sparse decode compatibility disabled')
            if kwargs.get('num_stages',1)!=1:
                raise ValueError('M3 HCU sparse decode requires num_stages=1')
            kwargs['num_stages']=1
            return launch(*args,**kwargs)
        return run


def bind(module):
    kernel=module._gqa_sparse_decode_kernel
    if isinstance(kernel,OneStageKernel):
        return
    source=inspect.getsource(module.minimax_m3_sparse_attn_decode)
    tree=ast.parse(source)
    function=next(x for x in tree.body if isinstance(x,ast.FunctionDef))
    if source_fingerprint(function)!=EXPECTED_SOURCE:
        raise RuntimeError('M3 sparse decode source drift; review launch contract')
    if op_disabled(OP):
        raise RuntimeError('M3 HCU sparse decode compatibility disabled')
    if not callable(getattr(kernel,'__getitem__',None)):
        raise TypeError('M3 sparse decode kernel launch ABI is unavailable')
    module._gqa_sparse_decode_kernel=OneStageKernel(kernel)
    from hcu_adapter.infra import registry
    registry.register(op=OP,impl='native-one-stage',target=TARGET+'._gqa_sparse_decode_kernel',
        mechanism=registry.MECH_REBIND,source=__name__,detail='Core M3 math; HCU one-stage decode launch; device qualification pending')


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname!=TARGET:
            return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path)
        if spec is None or spec.loader is None:
            raise ImportError('M3 sparse decode module is unavailable')
        original=spec.loader
        class Loader:
            def create_module(self,spec):
                create=getattr(original,'create_module',None)
                return create(spec) if create else None
            def exec_module(self,module):
                original.exec_module(module)
                # Do not swallow ABI/owner failures at a required model boundary.
                bind(module)
        spec.loader=Loader()
        return spec


def compile_factor():
    from pathlib import Path
    if op_disabled(OP):
        return 'minimax-m3-sparse-stock'
    module=sys.modules.get(TARGET)
    if module is not None and not isinstance(module._gqa_sparse_decode_kernel,OneStageKernel):
        raise RuntimeError('M3 sparse decode provider changed owner')
    digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return 'minimax-m3-sparse-one-stage:'+EXPECTED_SOURCE+':'+digest


def install():
    from hcu_adapter.bridges.vllm import detect_hcu, _installed_vllm_version
    from packaging.version import Version
    hardware=detect_hcu()
    if not hardware.detected or hardware.architecture not in ('gfx936','gfx938'):
        return False
    version=Version(_installed_vllm_version())
    if version.epoch or version.release[:2]!=(0,33):
        return False
    from vllm import envs
    factor='VLLM_HCU_MINIMAX_M3_SPARSE'
    previous=envs.environment_variables.get(factor)
    if previous not in (None,compile_factor):
        raise RuntimeError('M3 sparse decode compile factor has a foreign owner')
    envs.environment_variables[factor]=compile_factor
    if TARGET in sys.modules:
        bind(sys.modules[TARGET])
    if not any(isinstance(f,Finder) for f in sys.meta_path):
        sys.meta_path.insert(0,Finder())
    return True
