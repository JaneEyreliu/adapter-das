# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from dataclasses import dataclass

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class EpShape:
    hidden: int
    top_k: int
    experts: int
    capacity: int

    def validate(self, size):
        if size < 1 or self.experts < 1 or self.experts % size:
            raise ValueError("Mori experts must divide evenly across the EP group")
        if not 1 <= self.top_k <= min(16, self.experts):
            raise ValueError(f"Invalid Mori top_k={self.top_k}")
        if self.capacity <= 0 or self.hidden <= 0:
            raise ValueError(f"Invalid Mori shape {self}")


def _connect(group, reserve):
    from mori.cco import Communicator

    rank = group.rank_in_group
    uid = Communicator.get_unique_id() if rank == 0 else None
    uid = group.broadcast_object(uid, src=0)
    comm = Communicator.init(group.world_size, rank, uid, reserve)
    try:
        info = comm.get_info()
        _LOG.info("HCU Mori CCO rank=%s topology=%s", rank, info)
        if info["rank"] != rank or info["world_size"] != group.world_size:
            raise RuntimeError(f"Mori EP communicator is in the wrong rank order: {info}")
        return comm, info
    except BaseException:
        comm.destroy()
        raise


class MoriLowLatency:
    normal = False

    def __init__(self, group, shape: EpShape, *, split=False):
        import torch
        from mori.ops.dispatch_combine_v2 import EpLowLatencyConfig, EpLowLatencyOp
        from mori.ops.dispatch_combine_v2.ep_plans import EpLowLatencyDispatchPlan

        size = group.world_size
        shape.validate(size)
        if shape.hidden % 512 or (size * shape.capacity) % 4:
            raise ValueError(f"Unaligned Mori INT8 shape {shape} for EP{size}")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Initialize Mori before graph capture")
        local = shape.experts // size
        plan = EpLowLatencyDispatchPlan.describe(
            world_size=size, hidden_dim=shape.hidden, max_tokens=shape.capacity,
            experts_per_rank=local, topk=shape.top_k,
        )
        cfg = EpLowLatencyConfig(
            hidden_dim=shape.hidden, max_num_inp_token_per_rank=shape.capacity,
            num_experts_per_rank=local, num_experts_per_token=shape.top_k, async_ll=split,
        )
        self.shape = shape
        self.split = split
        self.comm, info = _connect(group, plan["arenaBytes"] + (512 << 20))
        try:
            if info["lsa_size"] != size or info["lsa_rank"] != group.rank_in_group:
                raise RuntimeError(
                    f"Mori LL needs one rank-ordered LSA domain, got {info}. "
                    "For split LSA domains use DeepEP LL on both decode nodes or the internode normal dispatcher."
                )
            self.op = EpLowLatencyOp(cfg, self.comm)
            # The bundled mori-opt lazily caches these per quantization variant
            # and per token count. Prime INT8 and use one maximum BF16 buffer.
            self.op._dispatch_buffers(1, 0)
            self._combined = self.op._combine_buffer(shape.capacity)
        except BaseException:
            self.comm.destroy()
            raise
        _LOG.info("HCU Mori EpLowLatencyOp INT8/BF16 EP%s shape=%s split=%s", size, shape, split)

    def dispatch(self, x, ids, weights, between=None):
        op = self.op
        send = op.low_latency_dispatch_send if self.split else op.low_latency_dispatch
        if not self.split and between is not None:
            raise ValueError("A Mori dispatch callback requires split mode")
        result = send(
            x, ids, weights, self.shape.capacity, self.shape.experts,
            quant_type=1, quant_group_size=0, fp8_round_scale=False,
        )
        if self.split:
            if between is not None:
                between()
            op.low_latency_dispatch_recv()
        return result

    def combine(self, x, ids, weights, handle, between=None):
        op = self.op
        if not self.split:
            if between is not None:
                raise ValueError("A Mori combine callback requires split mode")
            return op.low_latency_combine(x, ids, weights, handle, out=self._combined[:ids.size(0)])
        output = op.low_latency_combine_send(x, ids, weights, handle, out=self._combined[:ids.size(0)])
        if between is not None:
            between()
        op.low_latency_combine_recv()
        return output

    def close(self):
        if self.op is not None:
            self.op.close()
            self.op = None
            self.comm.destroy()


class MoriNormal:
    normal = True
    split = False

    def __init__(self, group, shape: EpShape):
        import torch
        from mori.ops.dispatch_combine_v2 import EpDispatchCombineConfig, EpDispatchCombineOp

        size = group.world_size
        shape.validate(size)
        if shape.hidden % 8:
            raise ValueError(f"Unaligned Mori BF16 shape {shape}")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Initialize Mori before graph capture")
        self.shape = shape
        rank = group.rank_in_group
        local = shape.experts // size
        self.first_expert = rank * local
        capacity = (shape.capacity + 63) // 64 * 64
        reserve = 16 * size * capacity * shape.hidden + (512 << 20)
        self.comm, info = _connect(group, reserve)
        try:
            lsa = info["lsa_size"]
            if lsa < 1 or size % lsa or rank % lsa != info["lsa_rank"]:
                raise RuntimeError(f"Mori needs contiguous LSA rank groups, got {info}")
            cu = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
            rdma = max(1, cu // 2)
            cfg = EpDispatchCombineConfig(
                rank=rank, world_size=size, gpu_per_node=lsa,
                hidden_dim=shape.hidden, max_num_inp_token_per_rank=shape.capacity,
                num_experts_per_rank=local, num_experts_per_token=shape.top_k,
                kernel_backend="hip", combine_mode="gather", quant_type="none",
                data_type=torch.bfloat16, num_qp_per_pe=2,
                dispatch_block_num=cu, combine_block_num=cu,
                warp_num_per_block=8, combine_warp_num_per_block=8,
                dispatch_rdma_block_num=rdma, combine_rdma_block_num=rdma,
                internode_kernel="v2_ll" if shape.capacity <= 512 else "v2",
            )
            self.op = EpDispatchCombineOp(cfg, self.comm)
        except BaseException:
            self.comm.destroy()
            raise
        _LOG.info(
            "HCU Mori EpDispatchCombineOp HIP BF16 EP%s LSA%s shape=%s internode=%s",
            size, lsa, shape, cfg.internode_kernel if size > lsa else "off",
        )

    def dispatch(self, x, ids, weights):
        import torch

        if x.dtype != torch.bfloat16:
            raise TypeError(f"Mori normal expects BF16 hidden states, got {x.dtype}")
        if x.shape[0] > self.shape.capacity:
            raise ValueError(f"Mori input rows {x.shape[0]} exceed capacity {self.shape.capacity}")
        return self.op.dispatch(
            x.contiguous(), weights.float().contiguous(), None, ids.int().contiguous(),
            return_routing=True,
        )

    def combine(self, x, handle):
        out, _ = self.op.combine(x.contiguous(), weights=None, routing=handle)
        return out

    def close(self):
        if self.op is not None:
            self.op.close()
            self.op = None
            self.comm.destroy()
