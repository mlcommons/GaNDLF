"""DirectML configuration and a synthetic radiology train/predict round trip."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
import torch
import yaml

from GANDLF.cli.main_run import main_run
from GANDLF.compute.accelerator import DirectMLAccelerator, trainer_device_options
from GANDLF.models.unet import unet


def _parameters() -> dict:
    return {
        "accelerator": "directml",
        "model": {
            "dimension": 2,
            "architecture": "resunet",
            "num_channels": 1,
            "base_filters": 4,
            "class_list": [0, 1],
            "final_layer": "softmax",
        },
        "modality": "rad",
        "problem_type": "segmentation",
        "num_epochs": 1,
        "num_workers_dataloader": 0,
        "q_max_length": 1,
        "q_samples_per_volume": 1,
        "loss_function": "dc",
        "data_preprocessing": {"normalize": None},
        "metrics": ["dice"],
        "patch_size": [32, 32],
        "nested_training": {"testing": 1, "validation": -2},
        "save_output": True,
    }


@pytest.mark.parametrize("accelerator", ["auto", "cpu", "gpu"])
def test_standard_devices_are_unchanged(accelerator: str):
    settings = {
        "accelerator": accelerator,
        "strategy": "ddp",
        "devices": 2,
        "num_nodes": 2,
        "precision": "16-mixed",
    }
    assert trainer_device_options(settings) == {**settings, "inference_mode": True}


@pytest.mark.parametrize(
    "overrides",
    [
        {"precision": "16-mixed"},
        {"strategy": "ddp"},
        {"num_nodes": 2},
        {"modality": "histo"},
        {"problem_type": "classification"},
    ],
)
def test_reject_unsupported_directml_settings(overrides: dict):
    with pytest.raises(ValueError, match="DirectML"):
        trainer_device_options({**_parameters(), **overrides})


@pytest.mark.parametrize(
    "override",
    [
        {"dimension": 3},
        {"amp": True},
        {"architecture": "fcn"},
        {"type": "openvino"},
        {"onnx_export": True},
    ],
)
def test_reject_unsupported_directml_models(override: dict):
    params = _parameters()
    params["model"].update(override)
    with pytest.raises(ValueError, match="DirectML"):
        trainer_device_options(params)


def test_directml_unavailable(monkeypatch):
    monkeypatch.setattr(
        DirectMLAccelerator, "is_available", staticmethod(lambda: False)
    )
    with pytest.raises(RuntimeError, match="torch-directml"):
        trainer_device_options(_parameters())


@pytest.mark.parametrize("devices, expected", [("auto", 1), (1, 1), ([0], 0)])
def test_directml_adapter_selection(monkeypatch, devices, expected: int):
    """Check default and explicit selection without initializing hardware."""
    backend = SimpleNamespace(
        device_count=lambda: 2,
        default_device=lambda: 1,
        device=lambda i: torch.device("privateuseone", i),
    )
    monkeypatch.setitem(sys.modules, "torch_directml", backend)
    params = {**_parameters(), "devices": devices, "precision": 32}
    options = trainer_device_options(params)
    assert options["devices"] == [expected]
    assert options["strategy"].root_device == torch.device("privateuseone", expected)
    assert options["inference_mode"] is False
    assert options["precision"] == "32"
    assert params["devices"] == devices


@pytest.mark.parametrize(
    "devices", [0, -1, 2, True, 1.0, [], [False], [0, 1], [2], [-1]]
)
def test_directml_invalid_adapter(monkeypatch, devices):
    backend = SimpleNamespace(device_count=lambda: 2)
    monkeypatch.setitem(sys.modules, "torch_directml", backend)
    with pytest.raises(ValueError, match="one device"):
        trainer_device_options({**_parameters(), "devices": devices})


def _write_inputs(
    tmp_path: Path, presplit: bool, num_channels: int
) -> tuple[str, Path, list[Path]]:
    """Build PNG inputs or pre-split volumes with nonunit spacing."""
    rows = []
    ext = ".nii.gz" if presplit else ".png"
    for i in range(3 if presplit else 2):
        mask = np.zeros((32, 48), dtype=np.uint8)
        mask[4 + i : 20, 5:26] = 1
        if presplit:
            mask = np.stack([mask, np.flipud(mask), mask])
        image, label = tmp_path / f"image{i}{ext}", tmp_path / f"label{i}{ext}"
        for path, array in ((image, mask * 200), (label, mask)):
            scan = sitk.GetImageFromArray(array)
            if presplit:
                scan.SetSpacing((0.8, 1.2, 3.0))
                scan.SetOrigin((5.0, -7.0, 22.0))
            sitk.WriteImage(scan, str(path))
        rows.append([f"case{i}", *([image] * num_channels), label])
    csv = tmp_path / "data.csv"
    channels = [f"Channel_{i}" for i in range(num_channels)]
    data = pd.DataFrame(rows, columns=["SubjectID", *channels, "Label"])
    data.to_csv(csv, index=False)
    training_csv = str(csv)
    if presplit:
        paths = [tmp_path / f"{name}.csv" for name in ("train", "valid", "test")]
        for index, path in enumerate(paths):
            data.iloc[[index]].to_csv(path, index=False)
        training_csv = ",".join(map(str, paths))
        data.drop(columns="Label").to_csv(csv, index=False)
    return training_csv, csv, [row[1] for row in rows]


def _check_masks(model_dir: Path, inputs: list[Path]) -> None:
    """Verify that every input yielded exactly one mask on the same image grid."""
    output_dir = model_dir / "output_inference"
    assert len(list(output_dir.glob("*/*_seg_process_rank_0.*"))) == len(inputs)
    for index, source in enumerate(inputs):
        scan = sitk.ReadImage(str(source))
        subject = f"case{index}"
        ext = "".join(source.suffixes)
        path = output_dir / subject / f"{subject}_seg_process_rank_0{ext}"
        prediction = sitk.ReadImage(str(path))
        assert prediction.GetSize() == scan.GetSize()
        assert prediction.GetSpacing() == pytest.approx(scan.GetSpacing())
        assert prediction.GetOrigin() == pytest.approx(scan.GetOrigin())
        assert prediction.GetDirection() == pytest.approx(scan.GetDirection())


@pytest.mark.parametrize("accelerator", ["cpu", "directml"])
@pytest.mark.parametrize("presplit", [False, True])
def test_segmentation_2d_roundtrip(
    tmp_path: Path, accelerator: str, presplit: bool, monkeypatch
):
    """Train, persist and reload a small model without downloading any scans."""
    if accelerator == "directml" and not DirectMLAccelerator.is_available():
        pytest.skip("Requires a DirectML device")

    params = _parameters()
    params.pop("problem_type")
    params["accelerator"] = accelerator
    if presplit:
        params["model"]["architecture"] = "unet"
        params["model"]["num_channels"] = 4
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(params))
    training_csv, csv, inputs = _write_inputs(
        tmp_path, presplit, params["model"]["num_channels"]
    )
    model_dir = tmp_path / "model"
    devices = set()
    predictions = []

    forward = unet.forward

    def record_device(model, images):
        devices.add((next(model.parameters()).device.type, images.device.type))
        output = forward(model, images)
        if not model.training:
            predictions.append(output.detach().cpu())
        return output

    monkeypatch.setattr(unet, "forward", record_device)
    main_run(training_csv, str(config), str(model_dir), True, False, False)
    expected = "privateuseone" if accelerator == "directml" else "cpu"
    assert devices == {(expected, expected)}
    devices.clear()
    predictions.clear()
    main_run(str(csv), str(config), str(model_dir), False, False, False)
    assert devices == {(expected, expected)}
    assert predictions

    _check_masks(model_dir, inputs)
    checkpoint = model_dir / (params["model"]["architecture"] + "_best.pth.tar")
    state = torch.load(checkpoint, weights_only=False)
    assert all(t.device.type == "cpu" for t in state["model_state_dict"].values())
    assert np.isfinite(state["loss"])
    assert state["optimizer_state_dict"]["state"]
    assert all(
        value.device.type == "cpu"
        for group in state["optimizer_state_dict"]["state"].values()
        for value in group.values()
        if isinstance(value, torch.Tensor)
    )
    if accelerator == "directml":
        on_adapter = torch.cat(predictions)
        predictions.clear()
        devices.clear()
        config.write_text(yaml.safe_dump({**params, "accelerator": "cpu"}))
        main_run(str(csv), str(config), str(model_dir), False, False, False)
        assert devices == {("cpu", "cpu")}
        torch.testing.assert_close(
            torch.cat(predictions), on_adapter, atol=1e-4, rtol=1e-4
        )
