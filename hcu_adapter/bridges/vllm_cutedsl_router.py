# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""HCU eligibility for the CUDA-only CuTeDSL LL BF16 router GEMM.

Core's normal GateLinear dispatch already requires CUDA. Its separate warmup
currently checks the package-only availability probe instead. Keep that probe
honest on HCU without changing device capabilities or any other warmup.
"""
import ast
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import inspect
import logging
from textwrap import dedent
from types import CodeType, FunctionType

from packaging.version import Version

TARGET = 'vllm.model_executor.kernels.linear.cute_dsl.ll_bf16'
MARKER = '_hcu_cutedsl_router_eligibility'
LOG = logging.getLogger('hcu.adapter')
_KNOWN_SOURCE = '''def is_available() -> bool:
    return is_cutedsl_available("ll_bf16_gemm")
'''
_KNOWN_AST = ast.dump(ast.parse(_KNOWN_SOURCE), include_attributes=False)
_KNOWN_CODE = next(value for value in compile(_KNOWN_SOURCE, '<router-contract>', 'exec').co_consts
                   if isinstance(value, CodeType))
_publication = None
_failure = None


class RouterCompatibilityError(RuntimeError):
    pass


def detect_hcu():
    # Framework identity stays in the existing platform bridge. Importing this
    # compatibility module alone must not import Torch or a serving framework.
    from .vllm import detect_hcu as detect

    return detect()


def _unavailable():
    return False


def _code_contract(code):
    return (code.co_code, code.co_consts, code.co_names, code.co_varnames,
            code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
            code.co_freevars, code.co_cellvars)


def _known_probe(function):
    if (not isinstance(function, FunctionType) or function.__closure__ is not None
            or function.__defaults__ is not None or function.__kwdefaults__ is not None
            or hasattr(function, MARKER)):
        return False
    try:
        if inspect.signature(function, follow_wrapped=False).parameters:
            return False
        source = dedent(inspect.getsource(function))
        return (ast.dump(ast.parse(source), include_attributes=False) == _KNOWN_AST
                and _code_contract(function.__code__) == _code_contract(_KNOWN_CODE))
    except (OSError, TypeError, ValueError, SyntaxError):
        return False


def _refuse(reason):
    global _failure
    if _failure is None:
        _failure = 'HCU CuTeDSL router eligibility ownership changed: ' + reason
    raise RouterCompatibilityError(_failure)


def require_healthy():
    """Reject mutation after publication; the pure False probe is fork-safe."""
    if _failure is not None:
        raise RouterCompatibilityError(_failure)
    if _publication is None:
        return
    module, function, token = _publication
    if getattr(module, 'is_available', None) is not function:
        _refuse('public function replaced')
    if (function.__code__ is not _unavailable.__code__
            or getattr(function, MARKER, None) is not token
            or function.__defaults__ is not None or function.__kwdefaults__ is not None):
        _refuse('published callable modified')


def install():
    """Publish only the known 0.33 probe; retain unknown/future official code."""
    global _publication
    require_healthy()
    if _publication is not None:
        return False
    if not detect_hcu().detected:
        return False
    try:
        release = Version(version('vllm')).release[:2]
    except PackageNotFoundError:
        return False
    if release != (0, 33):
        return False
    try:
        module = import_module(TARGET)
    except ModuleNotFoundError as error:
        # An absent public target is optional. A dependency failure inside an
        # existing target (quack, native bindings, etc.) must still propagate.
        if error.name and (error.name == TARGET or TARGET.startswith(error.name + '.')):
            return False
        raise
    function = getattr(module, 'is_available', None)
    if not _known_probe(function):
        LOG.info('HCU CuTeDSL router eligibility: retain unknown official probe %s.is_available', TARGET)
        return False
    token = object()
    setattr(function, MARKER, token)
    # Preserve function identity, defaults and annotations for imported aliases.
    # The replacement has no globals, closure, native calls or device state.
    function.__code__ = _unavailable.__code__
    _publication = module, function, token
    return True
