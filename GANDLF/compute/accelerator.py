"""Translate GaNDLF device settings into Lightning trainer arguments."""

import logging
from typing import Any

import torch
from lightning.pytorch.accelerators import Accelerator
from lightning.pytorch.strategies import SingleDeviceStrategy


class _DirectMLStrategy(SingleDeviceStrategy):
    """Allow DirectML training even if CPU autograd ran before adapter discovery."""

    def backward(
        self,
        closure_loss: torch.Tensor,
        optimizer: torch.optim.Optimizer | None,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        # An already initialized autograd engine lacks a worker queue for the
        # newly registered backend. Use the calling thread just for this pass.
        with torch.autograd.set_multithreading_enabled(False):
            return super().backward(closure_loss, optimizer, *args, **kwargs)


class DirectMLAccelerator(Accelerator):
    """One explicitly requested DirectML adapter per trainer."""

    @staticmethod
    def is_available() -> bool:
        """Check the optional runtime only when DirectML is requested."""
        try:
            import torch_directml
        except (ImportError, OSError):
            return False
        return torch_directml.device_count() > 0

    @staticmethod
    def auto_device_count() -> int:
        """Use a single adapter per process."""
        return 1

    @staticmethod
    def parse_devices(devices: int | str | list[int]) -> list[int]:
        """Resolve the default adapter or validate an explicit list of one index."""
        import torch_directml

        if devices in ("auto", "1") or (
            isinstance(devices, int) and not isinstance(devices, bool) and devices == 1
        ):
            return [torch_directml.default_device()]
        if (
            isinstance(devices, list)
            and len(devices) == 1
            and isinstance(devices[0], int)
            and not isinstance(devices[0], bool)
            and 0 <= devices[0] < torch_directml.device_count()
        ):
            return devices
        raise ValueError(
            "DirectML needs one device. Set devices to 1 or [adapter_index]."
        )

    @staticmethod
    def get_parallel_devices(devices: list[int]) -> list[torch.device]:
        """Return the selected adapter as a PyTorch device."""
        import torch_directml

        return [torch_directml.device(devices[0])]

    def setup_device(self, device: torch.device) -> None:
        """Check the selected adapter before the first batch."""
        import torch_directml

        if device.type != "privateuseone":
            raise ValueError(f"Expected a DirectML device, got {device}")
        torch.ones(1).to(device).cpu()
        logging.getLogger(__name__).info(
            "Using DirectML adapter %s (%s)",
            device.index,
            torch_directml.device_name(device.index).rstrip("\x00"),
        )

    def teardown(self) -> None:
        """Let DirectML manage the adapter lifetime."""


def _validate_directml(parameters: dict, precision: str) -> None:
    """Reject incompatible modes before initializing the adapter."""
    model = parameters["model"]
    if (
        parameters.get("strategy", "auto") != "auto"
        or parameters.get("num_nodes", 1) != 1
    ):
        raise ValueError("DirectML requires strategy: auto and one node.")
    if precision not in ("32", "32-true") or model.get("amp"):
        raise ValueError("DirectML requires float32 precision and model.amp: false.")
    if (
        parameters["modality"] != "rad"
        or parameters["problem_type"] != "segmentation"
        or model.get("type", "torch") != "torch"
        or model["dimension"] != 2
        or model["architecture"] not in ("unet", "resunet")
    ):
        raise ValueError(
            "DirectML supports 2D radiology segmentation with UNet or ResUNet."
        )
    if model.get("onnx_export") or parameters.get("differential_privacy"):
        raise ValueError(
            "DirectML does not support ONNX export or differential privacy."
        )


def trainer_device_options(parameters: dict) -> dict:
    """Resolve the device once per trainer, leaving the saved config serializable."""
    accelerator = parameters.get("accelerator", "auto")
    strategy = parameters.get("strategy", "auto")
    devices = parameters.get("devices", "auto")
    num_nodes = parameters.get("num_nodes", 1)
    precision = parameters.get("precision", "32")
    if accelerator == "directml" and precision == 32:
        precision = "32"
    if accelerator not in ("cpu", "gpu", "auto", "directml"):
        raise ValueError(f"Invalid accelerator selected: {accelerator}")
    if strategy not in ("auto", "ddp"):
        raise ValueError(f"Invalid strategy selected: {strategy}")
    if precision not in (
        "64",
        "64-true",
        "32",
        "32-true",
        "16",
        "16-mixed",
        "bf16",
        "bf16-mixed",
    ):
        raise ValueError(f"Invalid precision selected: {precision}")

    if accelerator == "directml":
        _validate_directml(parameters, precision)
        accelerator = DirectMLAccelerator()
        if not accelerator.is_available():
            raise RuntimeError(
                "DirectML requires torch-directml and a compatible GPU. "
                "Install GaNDLF with the directml extra on Windows or select accelerator: cpu."
            )
        devices = accelerator.parse_devices(devices)
        device = accelerator.get_parallel_devices(devices)[0]
        strategy = _DirectMLStrategy(device=device)

    return {
        "accelerator": accelerator,
        "strategy": strategy,
        "devices": devices,
        "num_nodes": num_nodes,
        "precision": precision,
        # DirectML needs tensor version counters. Lightning uses no_grad here.
        "inference_mode": parameters.get("accelerator") != "directml",
    }
