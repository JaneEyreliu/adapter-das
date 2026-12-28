# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Fixed reduction order for the unquantized parts of IndexerKPool."""

from functools import wraps

import torch


def _linear(x, weight):
    # The same (16,32,16) tile for a single token, a full prefill or a
    # cached-prefix extend. The kernel accumulates in FP32 and stores x.dtype.
    from .glm53_invariant_mla import fp32_bmm

    if not x.numel():
        return x.new_empty((x.shape[0], weight.shape[0]))
    return fp32_bmm(x.unsqueeze(0), weight.T.unsqueeze(0)).squeeze(0)


def _fix_projection(layer, unquantized):
    method = layer.quant_method
    if type(method) is not unquantized:
        return  # Preserve block FP8 weights, scales and quantized dispatch.
    original = method.apply

    @wraps(original)
    def apply(module, x, bias=None):
        w = module.weight
        if (
            bias is None and x.ndim == 2 and x.is_cuda and x.dtype == w.dtype
            and x.dtype in (torch.float32, torch.bfloat16)
        ):
            return _linear(x, w)
        return original(module, x, bias)

    method.apply = apply


def butterfly128(x):
    """Same seven FP32 stages and final scale as KPool's _hadamard128."""
    if x.is_cuda:
        from .kpool_rotation import rotate

        return rotate(x)
    y = x.float()
    for stride in (1, 2, 4, 8, 16, 32, 64):
        a, b = y.reshape(*x.shape[:-1], 64 // stride, 2, stride).unbind(-2)
        y = torch.stack((a + b, a - b), dim=-2).reshape_as(x)
    return (y * (128 ** -0.5)).to(x.dtype)


def install(module):
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    cls = module.IndexerKPool
    original_init = cls.__init__
    if getattr(original_init, "_hcu_fixed_kpool", False):
        return
    original_rotate = module.rotate_activation
    original_qk = cls._get_q_k_bf16
    original_write = cls._compress_write

    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        for layer in (self.wq_b, self.wk, self.weights_proj):
            _fix_projection(layer, UnquantizedLinearMethod)

    @wraps(original_rotate)
    def rotate(x):
        if x.shape[-1] == 128 and x.dtype == torch.bfloat16:
            return butterfly128(x)
        return original_rotate(x)

    # Short prefill omits Q but still writes K. Cover both the direct F.linear
    # in _compress_write and the optional overlapped decode projection.
    def gate(self, x, gate_score):
        if gate_score is not None:
            return gate_score
        w = self.index_kpool_compress_gate
        if x.ndim != 2 or not x.is_cuda or x.dtype != w.dtype or x.dtype != torch.bfloat16:
            return torch.nn.functional.linear(x, w)
        return _linear(x, w)

    @wraps(original_write)
    def write(self, x, key, positions, forward_batch, layer_id, metadata,
              gate_score=None, return_compressed=False, write_cache=True):
        return original_write(
            self, x, key, positions, forward_batch, layer_id, metadata,
            gate_score=gate(self, x, gate_score), return_compressed=return_compressed,
            write_cache=write_cache,
        )

    @wraps(original_qk)
    def qk(self, q_lora, x, positions, enable_dual_stream, forward_batch,
           precompute_compress_gate=False, precompute_head_gate=False):
        score = None
        if enable_dual_stream and precompute_compress_gate:
            self.compress_gate_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.compress_gate_stream):
                score = gate(self, x, None)
        q, k, _, weights = original_qk(
            self, q_lora, x, positions, enable_dual_stream, forward_batch,
            precompute_compress_gate=False, precompute_head_gate=precompute_head_gate,
        )
        return q, k, score, weights

    # Avoid separate compiled gate graphs for overlap and non-overlap. Both
    # use the same projection and the same two FP32 scale multiplications.
    def project(self, x):
        return self.weights_proj(x.float())[0] * self.n_heads**-0.5

    def resolve(self, x, q_scale, head_weights):
        weights = project(self, x) if head_weights is None else head_weights
        return weights.unsqueeze(-1) * q_scale * self.softmax_scale

    init._hcu_fixed_kpool = True
    cls.__init__ = init
    cls._compress_write = write
    cls._get_q_k_bf16 = qk
    cls._compute_gate_score_if_missing = gate
    cls._project_and_scale_head_gates = project
    cls._resolve_head_gate_weights = resolve
    module.rotate_activation = rotate
