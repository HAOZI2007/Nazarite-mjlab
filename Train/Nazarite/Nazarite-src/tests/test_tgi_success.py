"""Velocity-command distance success criterion used by TGI's terrain sampler."""

import torch

from nazarite.TGI.env.mjlab_sim import _distance_success


def test_success_uses_accumulated_and_remaining_command_distance() -> None:
    result = _distance_success(
        walked=torch.tensor([4.2, 1.5, 0.2]),
        commanded_distance=torch.tensor([1.0, 1.0, 0.2]),
        command_speed=torch.tensor([1.0, 0.5, 0.1]),
        remaining_time=torch.tensor([4.0, 2.0, 4.0]),
        survived=torch.tensor([False, False, True]),
        terrain_half_length=4.0,
    )

    assert torch.equal(result, torch.tensor([True, False, True]))
