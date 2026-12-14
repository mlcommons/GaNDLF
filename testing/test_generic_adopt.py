"""Check that installing a non-fused optimizer needs no fused PyTorch helpers."""

import pytest
import torch

from GANDLF.optimizers.thirdparty.adopt import ADOPT, adopt


def test_adopt_cpu_step():
    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = ADOPT([parameter], foreach=False)
    # ADOPT uses the first gradient to initialize the second moment.
    for _ in range(2):
        optimizer.zero_grad()
        parameter.square().sum().backward()
        optimizer.step()
    assert torch.all(parameter < 1)


def test_adopt_rejects_fused():
    with pytest.raises(RuntimeError, match="fused"):
        ADOPT([torch.nn.Parameter(torch.ones(2))], fused=True)
    with pytest.raises(RuntimeError, match="fused"):
        adopt(
            [],
            [],
            [],
            [],
            [],
            fused=True,
            beta1=0.9,
            beta2=0.999,
            lr=0.001,
            weight_decay=0,
            decoupled=False,
            eps=1e-6,
            maximize=False,
        )
