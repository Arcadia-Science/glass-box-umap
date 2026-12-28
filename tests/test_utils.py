import platform

import pytest
import torch
from glass_box_umap import GlassBoxUMAP
from glass_box_umap.utils import get_default_device


@pytest.mark.parametrize(
    ("torch_version", "macos_version", "expected"),
    [
        ("2.14.1", "14.1", "mps"),
        ("2.15.0", "14.1", "cpu"),
        ("2.16.0", "14.7.1", "cpu"),
        ("2.15.0", "15.0", "mps"),
    ],
)
def test_default_device_with_mps(monkeypatch, torch_version, macos_version, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch, "__version__", torch_version)
    monkeypatch.setattr(platform, "mac_ver", lambda: (macos_version, ("", "", ""), "arm64"))

    assert get_default_device() == torch.device(expected)
    assert GlassBoxUMAP().to("mps")._device == torch.device("mps")
