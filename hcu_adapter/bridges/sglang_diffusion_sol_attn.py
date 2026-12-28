# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionMetadata,
    trailing_padding_used_len,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sol_attn import (
    SolAttnBackend,
    SolAttnImpl,
    _get_sol_attn_runtime_config,
)


def _load_sol_attn_das():
    try:
        from sol_attn_das import sol_attn
    except (ImportError, OSError, RuntimeError) as error:
        raise ImportError(
            'HCU Sol-Attn could not import sol-attn-das. Install a compatible '
            f'sol-attn-das wheel and its dependencies in the SGLang environment: {error}'
        ) from error
    if not callable(sol_attn):
        raise ImportError('The installed sol-attn-das wheel does not export a callable sol_attn')
    return sol_attn


def _get_hcu_sol_attn_config() -> dict:
    config = _get_sol_attn_runtime_config()
    if config['dense_backend'] != 'fa':
        raise ValueError("HCU Sol-Attn DAS requires dense_backend='fa' (DTK FA2)")
    if config['kv_splits'] not in (None, 'auto', 1, '1'):
        raise ValueError("HCU Sol-Attn DAS requires kv_splits=1 or 'auto'")
    return config


class HcuSolAttnBackend(SolAttnBackend):
    @staticmethod
    def get_impl_cls() -> type[HcuSolAttnImpl]:
        return HcuSolAttnImpl


class HcuSolAttnImpl(SolAttnImpl):
    def __init__(self, *args, packed_trailing_padding: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        if self.causal:
            raise ValueError('HCU Sol-Attn DAS only supports noncausal attention')
        self.packed_trailing_padding = packed_trailing_padding
        self._sol_attn = _load_sol_attn_das()

    def _run_das(self, query, key, value, config) -> torch.Tensor:
        return self._sol_attn(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            scale=self.softmax_scale,
            tau=config['tau'],
            thresh_type=config['thresh_type'],
            kv_splits=1,
            sink_start=config['sink_start'],
            sink_tokens=config['sink_tokens'],
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
    ) -> torch.Tensor:
        config = _get_hcu_sol_attn_config()
        if not self._should_use_dense():
            return self._run_das(query, key, value, config)

        from flash_attn import flash_attn_func

        output = flash_attn_func(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            dropout_p=0.0,
            softmax_scale=self.softmax_scale,
            causal=self.causal,
        )
        return output[0] if isinstance(output, tuple) else output

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        config = _get_hcu_sol_attn_config()
        bounds = cu_seqlens_host
        if bounds is None:
            bounds = tuple(cu_seqlens.tolist())
        total = query.shape[0]
        if len(bounds) < 2 or bounds[0] != 0 or bounds[-1] != total:
            raise ValueError('HCU Sol-Attn DAS requires packed bounds spanning all tokens')
        if any(start > stop for start, stop in zip(bounds, bounds[1:])):
            raise ValueError('HCU Sol-Attn DAS requires nondecreasing packed bounds')
        if total == 0:
            return torch.empty_like(query)

        used = None
        if self.packed_trailing_padding:
            used = trailing_padding_used_len(total, max_seqlen, bounds)
        if used == 0:
            return torch.zeros_like(query)
        if used is not None:
            # H3 packs alignment padding as a second segment. Preserve the
            # packed output shape for the projection and Ulysses exchange.
            query, key, value = query[:used], key[:used], value[:used]
            cu_seqlens = cu_seqlens[:2]
            bounds = (0, used)

        if self._should_use_dense():
            from hcu_adapter.bridges.sglang_diffusion_fa2 import _dtk_forward_varlen

            output = _dtk_forward_varlen(
                query,
                key,
                value,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                dropout_p=0.0,
                softmax_scale=self.softmax_scale,
                causal=self.causal,
            )
        else:
            output = self._run_packed_das(query, key, value, bounds, config)

        if used is None:
            return output
        padded = output.new_zeros((total, *output.shape[1:]))
        padded[:used] = output
        return padded

    def _run_packed_das(self, query, key, value, bounds, config) -> torch.Tensor:
        segments = [(start, stop) for start, stop in zip(bounds, bounds[1:]) if start < stop]
        if len(segments) == 1:
            return self._run_das(
                query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0), config
            ).squeeze(0)

        output = torch.empty_like(query)
        for start, stop in segments:
            output[start:stop] = self._run_das(
                query[start:stop].unsqueeze(0),
                key[start:stop].unsqueeze(0),
                value[start:stop].unsqueeze(0),
                config,
            ).squeeze(0)
        return output
