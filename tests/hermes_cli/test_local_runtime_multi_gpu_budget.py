"""Regression for #171881: with several NVIDIA cards, the budget must follow the largest.

nvidia-smi lists cards in PCI order and the CUDA driver enumerates device 0 first, so on a
hybrid machine (internal laptop GPU plus an eGPU) the probe used to budget against the small
card and treat models the big one holds as too large. llama.cpp places layers on the largest
card it sees, so both probes pick the largest device and keep its identity.
"""

from __future__ import annotations

from types import SimpleNamespace

import hermes_cli.local_runtime.hardware as hw

GIB = 1 << 30
SMALL = "8192, 7900, NVIDIA RTX A4000 Laptop GPU, 0x1E1310DE, 292, 3"
LARGE = "97887, 97000, NVIDIA RTX PRO 6000 Blackwell, 0x2E0310DE, 887, 12"


def _two_cards(monkeypatch, stdout: str):
    monkeypatch.setattr(hw, "_gpu_query_cache", None)
    monkeypatch.setattr(hw, "_nvidia_smi_path", lambda: "nvidia-smi")
    monkeypatch.setattr(hw.subprocess, "run",
                        lambda argv, **kwargs: SimpleNamespace(returncode=0, stdout=stdout))


def test_the_largest_card_sets_the_budget_when_nvidia_smi_lists_several(monkeypatch):
    _two_cards(monkeypatch, f"{SMALL}\n{LARGE}\n")

    total, free, name, pci = hw._nvidia_vram()

    assert total == 97887 << 20
    assert free == 97000 << 20
    assert name == "NVIDIA RTX PRO 6000 Blackwell"
    assert pci == 0x2E0310DE


def test_an_unreadable_row_does_not_lose_the_card_before_it(monkeypatch):
    _two_cards(monkeypatch, f"{SMALL}\nnot, a, gpu, row, at, all\n")

    total, _, name, _ = hw._nvidia_vram()

    assert total == 8192 << 20
    assert name == "NVIDIA RTX A4000 Laptop GPU"


class _FakeCuda:
    """Driver API surface used by ``_cuda_driver_pool``: two devices, the second one larger."""

    def __init__(self):
        self.sizes = {0: 8 * GIB, 1: 96 * GIB}
        self.integrated = {0: True, 1: False}

    def cuInit(self, flags):
        return 0

    def cuDeviceGetCount(self, count):
        count._obj.value = len(self.sizes)
        return 0

    def cuDeviceGet(self, dev, index):
        dev._obj.value = index
        return 0

    def cuDeviceTotalMem_v2(self, total, dev):
        total._obj.value = self.sizes[dev.value]
        return 0

    def cuDeviceGetAttribute(self, attr, attribute, dev):
        assert attribute == hw._CU_DEVICE_ATTRIBUTE_INTEGRATED
        attr._obj.value = int(self.integrated[dev.value])
        return 0


def test_the_driver_pool_reads_the_largest_cuda_device(monkeypatch):
    import ctypes

    fake = _FakeCuda()
    monkeypatch.setattr(ctypes, "CDLL", lambda name: fake)

    assert hw._cuda_driver_pool() == (96 * GIB, False)
