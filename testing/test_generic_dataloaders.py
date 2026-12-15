"""Regression tests for Lightning loaders without data worker processes."""

from unittest.mock import patch

import pytest
import torch
import torchio as tio

from GANDLF.data import lightning_datamodule as dm


def test_queue_owns_its_workers():
    """A preinitialized TorchIO queue cannot be pickled by a spawn worker."""
    image = tio.ScalarImage(tensor=torch.zeros(1, 8, 8, 1))
    queue = tio.Queue(
        tio.SubjectsDataset([tio.Subject(image=image)]),
        max_length=1,
        samples_per_volume=1,
        sampler=tio.UniformSampler((4, 4, 1)),
        num_workers=0,
    )
    params = {"num_workers_dataloader": 2, "prefetch_factor_dataloader": 4}
    loader = torch.utils.data.DataLoader(queue, **dm._loader_options(params, queue))
    assert loader.num_workers == 0
    assert loader.prefetch_factor is None
    assert next(iter(loader))["image"][tio.DATA].shape == (1, 1, 4, 4, 1)


@pytest.mark.parametrize(
    "settings, workers, prefetch",
    [
        ({}, 1, 2),
        ({"num_workers_dataloader": 0}, 0, None),
        ({"num_workers_dataloader": 0, "prefetch_factor_dataloader": 4}, 0, None),
        ({"num_workers_dataloader": 2, "prefetch_factor_dataloader": 4}, 2, 4),
    ],
)
def test_lightning_dataloaders(settings: dict, workers: int, prefetch: int | None):
    """Exercise the actual DataLoader constructor for every radiology stage."""
    params = {"modality": "rad", "batch_size": 2, **settings}
    with (
        patch.object(dm, "TrainingSubsetDataParser") as train,
        patch.object(dm, "ValidationSubsetDataParser") as val,
        patch.object(dm, "TestSubsetDataParser") as test,
        patch.object(dm, "InferenceSubsetDataParserRadiology") as predict,
    ):
        for parser in (train, val, test, predict):
            parser.return_value.create_subset_dataset.return_value = [0, 1]
            parser.return_value.get_params_extended_with_subset_data.return_value = (
                params
            )
        data = {"training": "train", "validation": "val", "testing": "test"}
        training = dm.GandlfTrainingDatamodule(data, params)
        inference = dm.GandlfInferenceDatamodule(None, params)

    for loader in (
        training.train_dataloader(),
        training.val_dataloader(),
        training.test_dataloader(),
        inference.predict_dataloader(),
    ):
        assert loader.num_workers == workers
        assert loader.prefetch_factor == prefetch
        if not workers:
            assert sorted(value.item() for batch in loader for value in batch) == [0, 1]
