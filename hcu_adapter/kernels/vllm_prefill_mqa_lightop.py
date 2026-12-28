"""Nonpaged gfx938 FP8 C4 scorer; Core retains cache and top-k ownership."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mask_intervals(Scores, Starts, Ends, WIDTH: tl.constexpr,
                    STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    start = tl.load(Starts + row)
    end = tl.load(Ends + row)
    valid = (columns < WIDTH) & (columns >= start) & (columns < end)
    values = tl.load(Scores + row.to(tl.int64) * STRIDE + columns,
                     mask=valid, other=float('-inf'))
    tl.store(Scores + row.to(tl.int64) * STRIDE + columns, values, mask=columns < WIDTH)


def fp8_mqa_logits(query, kv, weights, starts, ends):
    from hcu_adapter.infra.kill_switch import op_disabled

    if op_disabled('vllm_sparse_indexer'):
        raise RuntimeError('C4 prefill scorer was disabled; restart the process')
    keys, scales = kv
    if (
        query.device.type != 'cuda' or not torch.version.hip
        or query.ndim != 3 or query.shape[1:] != (64, 128)
        or query.dtype != torch.float8_e4m3fn or not query.is_contiguous()
        or keys.ndim != 2 or keys.shape[1] != 128
        or keys.dtype != query.dtype or not keys.is_contiguous()
        or weights.shape != query.shape[:2] or weights.dtype != torch.float32
        or not weights.is_contiguous() or scales.dtype != torch.float32
        or scales.numel() != keys.shape[0] or not scales.is_contiguous()
        or starts.shape != (query.shape[0],) or ends.shape != starts.shape
        or starts.dtype != torch.int32 or ends.dtype != torch.int32
        or not starts.is_contiguous() or not ends.is_contiguous()
        or any(tensor.device != query.device for tensor in (keys, scales, weights, starts, ends))
    ):
        raise ValueError('C4 scorer requires HIP FP8FN Q[M,64,128], K[N,128], FP32 weights/scales and INT32 intervals')
    architecture = torch.cuda.get_device_properties(query.device).gcnArchName.split(':')[0]
    if architecture != 'gfx938':
        raise ValueError('Native C4 FP8 scorer is qualified on gfx938 only')
    with torch.cuda.device(query.device):
        if not query.shape[0] or not keys.shape[0]:
            return torch.empty((query.shape[0], keys.shape[0]), device=query.device,
                               dtype=torch.float32)
        from lightop.attention import mqa_logits
        from vllm.logger import init_logger

        init_logger('vllm.hcu.deepseek_v4_indexer').info_once(
            'HCU C4 prefill scorer: LightOp gfx938 FP8, owned logits and bounded scratch'
        )
        output = mqa_logits(query, keys, weights, starts, ends, scales.reshape(-1))
        if (output.shape != (query.shape[0], keys.shape[0])
                or output.dtype != torch.float32 or output.device != query.device
                or output.stride(1) != 1):
            raise RuntimeError('Native C4 prefill scorer returned an incompatible output')
        _mask_intervals[(query.shape[0], triton.cdiv(keys.shape[0], 1024))](
            output, starts, ends, keys.shape[0], output.stride(0), 1024, num_warps=4,
        )
        return output
