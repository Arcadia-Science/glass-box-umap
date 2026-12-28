import platform
from typing import cast

import torch
from packaging.version import Version
from pytorch_lightning.accelerators import Accelerator, AcceleratorRegistry


def get_default_device() -> torch.device:
    """Detect the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        # PyTorch 2.15+ can report MPS as available on unsupported macOS versions.
        # https://github.com/pytorch/pytorch/issues/204594
        if (
            Version(torch.__version__).release >= (2, 15)
            and Version(platform.mac_ver()[0]).major < 15
        ):
            return torch.device("cpu")
        return torch.device("mps")
    return torch.device("cpu")


def current_device_memory_bytes(device: torch.device) -> int | None:
    """Bytes currently held by live tensors on ``device``. ``None`` on CPU."""
    if device.type == "cuda":
        return torch.cuda.memory_allocated(device)
    if device.type == "mps":
        return torch.mps.current_allocated_memory()
    return None


def device_to_lightning_acceleration_config(
    device: torch.device,
) -> tuple[str | Accelerator, int | list[int] | str]:
    """Translates a PyTorch device into Lightning `accelerator` and `devices` arguments.

    Notes:
        - If you want multi-device acceleration, don't use this function (it's not
          supported).

    Behaviors:
        1. "cuda:n": Restricts training to ONLY that specific GPU
           (returns `devices=[n]`).
        2. "cuda": Defaults to `devices=1` (the first available GPU).
        3. "cpu"/"mps"/others: Defaults to "auto", allowing Lightning to manage
           platform-specific optimizations.

    Args:
        device: The target torch.device.

    Returns:
        A tuple of (accelerator, devices) ready to be unpacked into pl.Trainer.
    """
    accelerator = device.type
    index = cast(int | None, device.index)

    # Fall back to CPU if Lightning says the accelerator isn't available.
    if (
        accelerator in AcceleratorRegistry
        and not AcceleratorRegistry[accelerator]["accelerator"].is_available()
    ):
        accelerator = "cpu"

    # Default to "auto" for CPU, MPS, or other accelerators.
    devices: int | list[int] | str = "auto"

    if accelerator == "cuda":
        if index is not None:
            # Use specified GPU index.
            devices = [index]
        else:
            # Use single-device behavior.
            devices = 1

    return accelerator, devices
