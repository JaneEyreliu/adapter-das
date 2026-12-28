# SPDX-License-Identifier: Apache-2.0
"""Fresh HCU sparse decode scheduling metadata for qualified providers."""
from __future__ import annotations

import logging
import os

import torch

from hcu_adapter.operator_contracts import supports_operator_contract

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

_LOG = logging.getLogger('vllm.hcu_adapter')
_qualified_plans = set()


def _plan_key(native, device):
    return (os.getpid(), device, native.flash_mla_with_kvcache,
            native.get_mla_metadata, native.FlashMLASchedMeta,
            native.flash_mla_cuda.sparse_decode_fwd)


def _native_matches(provider, factory, metadata, device):
    from flash_mla import flash_mla_interface as native

    extension = getattr(native, 'flash_mla_cuda', None)
    if (provider is not native.flash_mla_with_kvcache
            or factory is not native.get_mla_metadata
            or type(metadata) is not native.FlashMLASchedMeta
            or not callable(getattr(extension, 'sparse_decode_fwd', None))):
        return False
    return (_plan_key(native, device) in _qualified_plans
            or supports_operator_contract(extension, 'sparse_decode_plan_h64'))


def _plan_lanes(rows):
    """Lane counts for the plan kernels: one covering ROWS, one covering ROWS + 1.

    Computed on the host on purpose: importing sglang v0.5.22/v0.5.23
    (srt/utils/common.py) replaces triton.next_power_of_2 with a plain function,
    and Triton 3.7 only calls constexpr_function wrappers inside a @triton.jit
    body -- a kernel that called it there stopped compiling in every process
    that had imported sglang (the K8s L1 lane, 86 cases). Stock Triton's wrapper
    serves the host side in both cases; the kernels take both widths as
    constexpr args.
    """
    return triton.next_power_of_2(rows), triton.next_power_of_2(rows + 1)


if triton is not None:
    @triton.jit
    def _simple_uniform_plan(Plan, Splits, smallest, capacity, one_per,
                             ROWS: tl.constexpr, SPLIT_LANES: tl.constexpr):
        chunks = tl.where(one_per, 1, smallest // capacity)
        chunk_size = tl.where(one_per, smallest, capacity)
        uniform_index = tl.arange(0, 512)
        uniform_part, uniform_field = uniform_index // 8, uniform_index % 8
        uniform_row, uniform_offset = uniform_part // chunks, uniform_part % chunks
        uniform_active = uniform_row < ROWS
        uniform_begin_req = tl.where(uniform_active, uniform_row, ROWS)
        uniform_end_req = tl.where(uniform_active, uniform_row, ROWS - 1)
        uniform_begin_block = tl.where(uniform_active, uniform_offset * chunk_size, 0)
        uniform_end_block = tl.where(uniform_active, (uniform_offset + 1) * chunk_size, smallest)
        uniform_split_idx = tl.where(uniform_active, uniform_offset, 0)
        uniform_split_flag = (uniform_active & (chunks > 1)).to(tl.int32)
        uniform_value = tl.where(uniform_field == 0, uniform_begin_req, 0)
        uniform_value = tl.where(uniform_field == 1, uniform_end_req, uniform_value)
        uniform_value = tl.where(uniform_field == 2, uniform_begin_block, uniform_value)
        uniform_value = tl.where(uniform_field == 3, uniform_end_block, uniform_value)
        uniform_value = tl.where(uniform_field == 4, uniform_split_idx, uniform_value)
        uniform_value = tl.where((uniform_field == 5) | (uniform_field == 6), uniform_split_flag, uniform_value)
        tl.store(Plan + uniform_index, uniform_value)
        uniform_row_index = tl.arange(0, SPLIT_LANES)
        tl.store(Splits + uniform_row_index, uniform_row_index * chunks, uniform_row_index <= ROWS)


    @triton.jit
    def _uniform_native_plan(Plan, Splits, smallest, capacity,
                             ROWS: tl.constexpr, SPLIT_LANES: tl.constexpr):
        # In work coordinates a row occupies blocks + the native five-unit
        # overhead. A part advances capacity units; landing inside a row's
        # overhead rounds forward to the next row. Uniform rows therefore
        # repeat after the first such rounding, even when rows > SM parts.
        stride = smallest + 5
        part_number = tl.arange(0, 64) + 1
        offset = (part_number * capacity) % stride
        period = tl.min(tl.where(offset >= smallest, part_number, 65), 0)
        zero_period = tl.min(tl.where(offset == 0, part_number, 65), 0)
        boundary_period = tl.minimum(period, zero_period)
        cycle_work = tl.cdiv(period * capacity, stride) * stride
        part = tl.arange(0, 64)
        begin = (part // period) * cycle_work + (part % period) * capacity
        end = ((part + 1) // period) * cycle_work + ((part + 1) % period) * capacity
        begin = tl.minimum(begin, ROWS * stride)
        end = tl.minimum(end, ROWS * stride)
        begin_row, begin_block = begin // stride, begin % stride
        end_row = tl.where(end % stride > 0, end // stride, end // stride - 1)
        end_block = tl.where(end % stride > 0, end % stride, smallest)
        active = begin_row < ROWS
        before_row = tl.maximum(begin_row * stride - 1, 0)
        prior_parts = (before_row // cycle_work) * period + tl.minimum(
            period - 1, (before_row % cycle_work) // capacity)
        prior_parts = tl.minimum(prior_parts, 63)
        prior_splits = prior_parts - prior_parts // boundary_period
        split_idx = part - part // boundary_period - prior_splits
        starts_split = (begin_block != 0) & active
        ends_split = (end_block != smallest) & active
        shared_split = starts_split | ends_split
        starts_split = tl.where(begin_row == end_row, shared_split, starts_split)
        ends_split = tl.where(begin_row == end_row, shared_split, ends_split)
        uniform_index = tl.arange(0, 512)
        uniform_part, uniform_field = uniform_index // 8, uniform_index % 8
        uniform_value = tl.where(uniform_field == 0, tl.gather(begin_row, uniform_part, 0), 0)
        uniform_value = tl.where(uniform_field == 1, tl.gather(end_row, uniform_part, 0), uniform_value)
        uniform_value = tl.where(uniform_field == 2, tl.gather(begin_block, uniform_part, 0), uniform_value)
        uniform_value = tl.where(uniform_field == 3, tl.gather(end_block, uniform_part, 0), uniform_value)
        uniform_value = tl.where(uniform_field == 4, tl.gather(tl.where(active, split_idx, 0), uniform_part, 0), uniform_value)
        uniform_value = tl.where(uniform_field == 5, tl.gather(starts_split.to(tl.int32), uniform_part, 0), uniform_value)
        uniform_value = tl.where(uniform_field == 6, tl.gather(ends_split.to(tl.int32), uniform_part, 0), uniform_value)
        tl.store(Plan + uniform_index, uniform_value)
        uniform_row_index = tl.arange(0, SPLIT_LANES)
        before_row = tl.maximum(uniform_row_index * stride - 1, 0)
        prior_parts = (before_row // cycle_work) * period + tl.minimum(
            period - 1, (before_row % cycle_work) // capacity)
        prior_parts = tl.minimum(prior_parts, 63)
        prefix = uniform_row_index + prior_parts - prior_parts // boundary_period
        tl.store(Splits + uniform_row_index, prefix, uniform_row_index <= ROWS)

    @triton.jit
    def _fresh_native_plan(Main, Extra, Plan, Splits,
                           ROWS: tl.constexpr, HAS_EXTRA: tl.constexpr,
                           LANES: tl.constexpr, SPLIT_LANES: tl.constexpr):
        lane = tl.arange(0, LANES)
        main = tl.load(Main + lane, lane < ROWS, other=0)
        blocks = tl.cdiv(tl.maximum(main, 1), 64)
        if HAS_EXTRA:
            extra = tl.load(Extra + lane, lane < ROWS, other=0)
            blocks += tl.cdiv(extra, 64)
        blocks = tl.where(lane < ROWS, blocks, 0)
        total = tl.sum(tl.where(lane < ROWS, blocks + 5, 0), 0)
        payload = tl.cdiv(total, 64) + 5
        smallest = tl.min(tl.where(lane < ROWS, blocks, 2147483647), 0)
        largest = tl.max(blocks, 0)
        capacity = payload - 5
        if smallest == largest:
            one_per = (capacity >= smallest) & (capacity - smallest <= 5)
            whole_chunks = (capacity < smallest) & (smallest % capacity == 0)
            chunks = tl.where(one_per, 1, smallest // capacity)
            if (one_per | whole_chunks) & (ROWS * chunks <= 64):
                _simple_uniform_plan(Plan, Splits, smallest, capacity, one_per, ROWS, SPLIT_LANES)
            else:
                _uniform_native_plan(Plan, Splits, smallest, capacity, ROWS, SPLIT_LANES)
        else:
            # Prefix work coordinates let each part find every completed row
            # with parallel reductions, rather than a serial loop over rows.
            prefix = tl.cumsum(tl.where(lane < ROWS, blocks + 5, 0), 0)
            cursor, req, block, split, prior_splits = 0, 0, 0, 0, 0
            tl.store(Splits, 0)
            for part in range(64):
                first_req, first_block, first_split = req, block, split
                starts_split = block != 0
                proposed = cursor + capacity
                rounded = tl.max(tl.where((lane < ROWS) & (prefix - 5 <= proposed), prefix, 0), 0)
                cursor = tl.minimum(total, tl.maximum(proposed, rounded))
                complete = (lane < ROWS) & (prefix <= cursor)
                next_req = tl.sum(complete.to(tl.int32), 0)
                before = tl.max(tl.where(complete, prefix, 0), 0)
                block = tl.where(next_req < ROWS, cursor - before, 0)
                prev_size = tl.sum(tl.where(lane == next_req - 1, blocks, 0), 0)
                tl.store(Splits + lane + 1, lane + 1 + prior_splits,
                         (lane >= req) & (lane < next_req) & (lane < ROWS))
                end_req = tl.where(block > 0, next_req, next_req - 1)
                end_block = tl.where(block > 0, block, prev_size)
                ends_split = block > 0
                shared_split = starts_split | ends_split
                starts_split = tl.where(first_req == end_req, shared_split, starts_split)
                ends_split = tl.where(first_req == end_req, shared_split, ends_split)
                field = tl.arange(0, 8)
                value = tl.where(field == 0, first_req, 0)
                value = tl.where(field == 1, end_req, value)
                value = tl.where(field == 2, first_block, value)
                value = tl.where(field == 3, end_block, value)
                value = tl.where(field == 4, first_split, value)
                value = tl.where(field == 5, starts_split.to(tl.int32), value)
                value = tl.where(field == 6, ends_split.to(tl.int32), value)
                tl.store(Plan + part * 8 + field, value)
                prior_splits += (block > 0).to(tl.int32)
                split = tl.where(block > 0, tl.where(next_req == req, split + 1, 1), 0)
                req = next_req


@torch.inference_mode()
def qualify_native_plan(device):
    """Compare live provider plans and output before enabling external metadata."""
    if triton is None:
        return False
    from flash_mla import flash_mla_interface as native

    extension = getattr(native, 'flash_mla_cuda', None)
    if not callable(getattr(extension, 'sparse_decode_fwd', None)):
        _LOG.info('HCU FlashMLA plan preflight requires the native sparse decode entry')
        return False
    device = torch.device(device)
    if device.type != 'cuda':
        return False
    if device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    if (getattr(props, 'gcnArchName', '').split(':')[0] != 'gfx938'
            or props.multi_processor_count != 64):
        return False
    key = _plan_key(native, device)
    if key in _qualified_plans:
        return True

    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return False
        try:
            values = torch.arange(256, device=device)
            kv = ((values[:, None] % 17).float() / 17).expand(-1, 512).bfloat16().contiguous()
            cos_sin = torch.zeros((256, 64), device=device)
            cos_sin[:, :32] = 1
            caches = {}
            for block in (32, 64):
                cache = torch.zeros((256 // block, block, 584), device=device, dtype=torch.uint8)
                torch.ops._C.fused_deepseek_v4_kv_rope_insert(
                    kv, cache, values, values, cos_sin, block, None, False)
                caches[block] = cache.unsqueeze(-2)
            for rows, uniform in ((1, False), (8, False), (48, False),
                                  (64, False), (65, False), (129, False),
                                  (65, True), (129, True)):
                q = torch.full((rows, 1, 64, 512), 0.25, device=device, dtype=torch.bfloat16)
                row = torch.arange(rows, device=device, dtype=torch.int32)
                for main_block, extra_block in ((32, 0), (64, 32), (32, 64)):
                    main_width, extra_width = 128, 512 if extra_block else 0
                    main_ids = (torch.arange(main_width, device=device, dtype=torch.int32)
                                % 256).repeat(rows, 1, 1)
                    extra_ids = ((torch.arange(extra_width, device=device, dtype=torch.int32)
                                  % 256).repeat(rows, 1, 1) if extra_block else None)
                    main = (row * 65) % (main_width + 1)
                    extra = (row * 127 + 65) % (extra_width + 1) if extra_block else None
                    if uniform:
                        main.fill_(main_width)
                        if extra is not None:
                            extra.fill_(extra_width)
                    args = dict(q=q, k_cache=caches[main_block], block_table=None,
                                cache_seqlens=None, head_dim_v=512, softmax_scale=512**-.5,
                                causal=False, is_fp8_kvcache=True, indices=main_ids,
                                topk_length=main, extra_k_cache=caches.get(extra_block),
                                extra_indices_in_kvcache=extra_ids, extra_topk_length=extra)
                    oracle = native.get_mla_metadata()[0]
                    expected, _ = native.flash_mla_with_kvcache(tile_scheduler_metadata=oracle, **args)
                    plan = torch.empty((64, 8), device=device, dtype=torch.int32)
                    splits = torch.empty((rows + 1,), device=device, dtype=torch.int32)
                    _fresh_native_plan[(1,)](main, extra, plan, splits, rows, extra is not None,
                                              *_plan_lanes(rows), num_warps=1)
                    op, osplits = oracle.tile_scheduler_metadata, oracle.num_splits
                    if (not isinstance(op, torch.Tensor) or not isinstance(osplits, torch.Tensor)
                            or op.shape != plan.shape or op.dtype != plan.dtype
                            or osplits.shape != splits.shape or osplits.dtype != splits.dtype):
                        _LOG.warning('HCU FlashMLA plan preflight found an incompatible metadata layout')
                        return False
                    active = op[:, 0] < rows
                    if (not torch.equal(plan[:, 0], op[:, 0])
                            or not torch.equal(plan[active, :7], op[active, :7])
                            or not torch.equal(splits, osplits)):
                        _LOG.warning('HCU FlashMLA plan preflight found different scheduling metadata')
                        return False
                    candidate = native.get_mla_metadata()[0]
                    candidate.tile_scheduler_metadata, candidate.num_splits = plan, splits
                    actual, _ = native.flash_mla_with_kvcache(tile_scheduler_metadata=candidate, **args)
                    live = main > 0 if extra is None else main + extra > 0
                    if not torch.equal(actual[live].contiguous().view(torch.uint8),
                                       expected[live].contiguous().view(torch.uint8)):
                        _LOG.warning('HCU FlashMLA plan preflight found different attention output')
                        return False
        except (AttributeError, TypeError, ValueError, torch.OutOfMemoryError) as error:
            _LOG.warning('HCU FlashMLA plan preflight unavailable: %s', error)
            return False

    _qualified_plans.add(key)
    _LOG.info('HCU FlashMLA external scheduling plan admitted after native preflight')
    return True


def prepare_native_plan(main, extra, native_heads, main_width, extra_width, provider, factory, cache_blocks):
    """Keep a fresh native object; fill supported plans from current counts."""
    metadata = factory()[0]
    if (triton is None or main.ndim != 1 or main.numel() == 0
            or native_heads != 64 or not 0 < main_width <= 2048 or main_width % 64
            or len(cache_blocks) != 2 or cache_blocks[0] not in (32, 64)
            or cache_blocks[1] not in ((0,) if extra is None else (32, 64))
            or (extra is None) != (extra_width == 0)
            or (extra is not None and (extra.shape != main.shape or not 0 < extra_width <= 2048 or extra_width % 64))):
        return metadata
    tensors = (main,) if extra is None else (main, extra)
    if not all(x.is_cuda and x.device == main.device and x.dtype == torch.int32 and x.is_contiguous() for x in tensors):
        return metadata
    props = torch.cuda.get_device_properties(main.device)
    if (getattr(props, 'gcnArchName', '').split(':')[0] != 'gfx938'
            or props.multi_processor_count != 64
            or not _native_matches(provider, factory, metadata, main.device)):
        return metadata
    plan = torch.empty((64, 8), device=main.device, dtype=torch.int32)
    splits = torch.empty((main.numel() + 1,), device=main.device, dtype=torch.int32)
    _fresh_native_plan[(1,)](main, extra, plan, splits, main.numel(), extra is not None,
                             *_plan_lanes(main.numel()), num_warps=1)
    metadata.tile_scheduler_metadata, metadata.num_splits = plan, splits
    return metadata
