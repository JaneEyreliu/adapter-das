from contextlib import nullcontext

import pytest
import torch

from hcu_adapter.kernels import kvcacheio_triton as transfer


class Indices:
    device = torch.device("cuda:0")

    def __init__(self, count):
        self.count = count

    def numel(self):
        return self.count

    def contiguous(self):
        return self


@pytest.mark.parametrize("address", [0, -1, 1 << 64, None])
@pytest.mark.parametrize("side", ["source", "destination"])
def test_nonempty_copy_rejects_invalid_address_before_driver(monkeypatch, address, side):
    def unexpected_driver(*args, **kwargs):
        raise AssertionError("invalid address reached the GPU driver")

    monkeypatch.setattr(transfer.torch.cuda, "device", unexpected_driver)
    source, destination = (address, 4096) if side == "source" else (4096, address)
    with pytest.raises(ValueError, match="valid device-accessible addresses"):
        transfer.copy_rows(source, destination, Indices(2), Indices(2), 8)


def test_empty_copy_accepts_null_addresses_without_initializing_driver(monkeypatch):
    def unexpected_driver(*args, **kwargs):
        raise AssertionError("empty copy initialized the GPU driver")

    monkeypatch.setattr(transfer.torch.cuda, "device", unexpected_driver)
    assert transfer.copy_rows(0, 0, Indices(0), Indices(0), 8) is None


def test_unsigned_64bit_addresses_are_preserved_at_launch(monkeypatch):
    calls = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(*args):
                calls.append((grid, args))
            return launch

    monkeypatch.setattr(transfer.torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(transfer, "_copy_rows", Kernel())
    source, destination = (1 << 63) + 4096, (1 << 63) + 8192
    transfer.copy_rows(source, destination, Indices(3), Indices(3), 9000, num_layers=2)
    assert len(calls) == 1
    assert calls[0][0] == (3, 2, 3)
    assert calls[0][1][:2] == (source, destination)
