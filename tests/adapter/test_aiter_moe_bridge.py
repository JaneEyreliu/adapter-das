import sys
import weakref
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hcu_adapter.features.aiter import aiter_moe


@pytest.fixture
def bridge(monkeypatch):
    calls = []
    shuffled = []
    vendor = ModuleType("aiter.moe")
    vendor.MoeQuantType = SimpleNamespace(FP8_W8A8="fp8", W8A8="int8")
    cfg = SimpleNamespace(need_shuffle=False, solution_type="moe_c")
    vendor.get_aiter_moe_config = lambda **kwargs: (True, cfg)

    def execute(*args, **kwargs):
        calls.append((args, kwargs))
        return args[0]

    def shuffle(w):
        assert not torch.is_grad_enabled()
        assert w.is_contiguous()
        out = w.view(torch.uint8).roll(1, -1).view(w.dtype)
        shuffled.append(weakref.ref(out))
        return out

    vendor.aiter_moe = execute
    package = ModuleType("aiter")
    package.moe = vendor
    ops = ModuleType("aiter.ops.shuffle")
    ops.moe_layout_shuffle_gemm2 = shuffle
    monkeypatch.setitem(sys.modules, "aiter", package)
    monkeypatch.setitem(sys.modules, "aiter.moe", vendor)
    monkeypatch.setitem(sys.modules, "aiter.ops.shuffle", ops)
    monkeypatch.setenv("HCU_FUSED_MOE_IMPL", "aiter")
    config = SimpleNamespace(
        inplace=False, no_combine=False, activation="silu",
        routed_scaling_factor=1.0, gemm1_alpha=None,
    )
    inputs = {
        "hidden_states": torch.ones(2, 4, dtype=torch.bfloat16),
        "w1": torch.arange(64).reshape(2, 8, 4).to(torch.float8_e4m3fn),
        "w2": torch.arange(32).reshape(2, 4, 4).to(torch.float8_e4m3fn),
        "topk_output": (torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.int32), None),
        "moe_runner_config": config,
        "use_fp8_w8a8": True,
        "use_int8_w8a8": False,
        "w1_scale": torch.ones(2, 8, 1),
        "w2_scale": torch.ones(2, 4, 1),
        "a1_scale": None,
        "block_shape": None,
    }
    return SimpleNamespace(
        inputs=inputs, calls=calls, shuffled=shuffled, cfg=cfg, vendor=vendor
    )


@pytest.mark.parametrize(
    "swiglu_limit,gemm1_clamp_limit,expected",
    [(10.0, None, 10.0), (10.0, 7.0, 10.0), (None, 7.0, 7.0),
     (None, None, None), (0.0, 7.0, 0.0)],
)
def test_model_swiglu_limit_reaches_vendor(
    bridge, swiglu_limit, gemm1_clamp_limit, expected
):
    config = bridge.inputs["moe_runner_config"]
    config.swiglu_limit = swiglu_limit
    config.gemm1_clamp_limit = gemm1_clamp_limit
    result = aiter_moe.try_aiter_fused_moe(**bridge.inputs)
    assert result is bridge.inputs["hidden_states"]
    assert len(bridge.calls) == 1
    assert bridge.calls[0][1]["gemm1_limit"] == expected
    assert not bridge.shuffled


@pytest.mark.parametrize("kind", ["tensor", "parameter", "inference"])
def test_moe_c_shuffles_each_weight_in_place_once(bridge, kind):
    bridge.cfg.need_shuffle = True
    snapshots = []
    for name in ("w1", "w2"):
        w = bridge.inputs[name]
        if kind == "parameter":
            w = torch.nn.Parameter(w, requires_grad=False)
        elif kind == "inference":
            with torch.inference_mode():
                w = w.clone()
        bridge.inputs[name] = w
        expected = w.view(torch.uint8).roll(1, -1)
        snapshots.append((w, w.data_ptr(), w.untyped_storage(), expected))

    for call in (1, 2):
        result = aiter_moe.try_aiter_fused_moe(**bridge.inputs)
        assert result is bridge.inputs["hidden_states"]
        assert len(bridge.calls) == call
        assert len(bridge.shuffled) == 2
        assert all(ref() is None for ref in bridge.shuffled)
        for i, (w, ptr, storage, expected) in enumerate(snapshots, start=1):
            assert bridge.calls[-1][0][i] is w
            assert w.data_ptr() == ptr and w.untyped_storage() is storage
            assert torch.equal(w.view(torch.uint8), expected)
            assert getattr(w, aiter_moe._SHUF_FLAG) is True
            assert not any(torch.is_tensor(v) for v in vars(w).values())


def test_external_shuffle_marker_is_preserved(bridge):
    w = bridge.inputs["w1"]
    w.is_shuffled = True
    assert aiter_moe._shuffled(w) is w
    assert w.is_shuffled and not bridge.shuffled


@pytest.mark.parametrize("kind", ["strided", "unmarkable", "capture"])
def test_temporary_shuffle_preserves_raw_storage(bridge, kind, monkeypatch):
    class Unmarkable(torch.Tensor):
        def __setattr__(self, name, value):
            raise AttributeError(name)

    w = bridge.inputs["w1"]
    if kind == "strided":
        w = w.transpose(1, 2)
    elif kind == "unmarkable":
        w = w.as_subclass(Unmarkable)
    else:
        monkeypatch.setattr(torch.Tensor, "is_cuda", True)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    raw = w.view(torch.uint8).clone()
    for _ in range(2):
        out = aiter_moe._shuffled(w)
        assert torch.equal(out.view(torch.uint8), raw.roll(1, -1))
        assert torch.equal(w.view(torch.uint8), raw)
        if kind == "capture":
            monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


@pytest.mark.parametrize("status,solution", [(False, "moe_c"), (True, "triton")])
def test_config_miss_preserves_raw_weights(bridge, monkeypatch, status, solution):
    monkeypatch.setenv("HCU_FUSED_MOE_IMPL", "auto")
    bridge.cfg.need_shuffle = True
    bridge.cfg.solution_type = solution
    bridge.vendor.get_aiter_moe_config = lambda **kwargs: (status, bridge.cfg)
    assert aiter_moe.try_aiter_fused_moe(**bridge.inputs) is None
    assert not bridge.shuffled and not bridge.calls


def test_raw_graph_keeps_its_layout_after_eager_hit(bridge, monkeypatch):
    monkeypatch.setenv("HCU_FUSED_MOE_IMPL", "auto")
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    bridge.cfg.solution_type = "triton"
    assert aiter_moe.try_aiter_fused_moe(**bridge.inputs) is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    bridge.cfg.solution_type = "moe_c"
    bridge.cfg.need_shuffle = True
    assert aiter_moe.try_aiter_fused_moe(**bridge.inputs) is not None
    for i, name in enumerate(("w1", "w2"), start=1):
        assert bridge.calls[0][0][i].data_ptr() != bridge.inputs[name].data_ptr()


@pytest.mark.parametrize("change", ["miss", "raw", "guard", "triton", "no_output"])
def test_shuffled_weights_never_fall_through(bridge, monkeypatch, change):
    monkeypatch.setenv("HCU_FUSED_MOE_IMPL", "auto")
    pkg = "sglang.srt.layers.moe.moe_runner.triton_utils"
    module = ModuleType(f"{pkg}.fused_moe")
    stock = Mock(spec=[])
    module.fused_experts = stock
    monkeypatch.setitem(sys.modules, pkg, ModuleType(pkg))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    aiter_moe.install()

    bridge.cfg.need_shuffle = True
    assert module.fused_experts(**bridge.inputs) is bridge.inputs["hidden_states"]
    assert len(bridge.calls) == 1
    bridge.inputs["hidden_states"] = bridge.inputs["hidden_states"][:1]
    bridge.inputs["topk_output"] = (torch.ones(1, 1), torch.zeros(1, 1), None)
    if change == "miss":
        bridge.cfg.solution_type = "triton"
    elif change == "raw":
        bridge.cfg.need_shuffle = False
    elif change == "guard":
        bridge.inputs["a1_scale"] = torch.ones(1)
    elif change == "triton":
        monkeypatch.setenv("HCU_FUSED_MOE_IMPL", "triton")
    else:
        bridge.vendor.aiter_moe = lambda *args, **kwargs: None
    with pytest.raises(RuntimeError, match="raw layout|no output"):
        module.fused_experts(**bridge.inputs)
    stock.assert_not_called()
    assert len(bridge.shuffled) == 2
